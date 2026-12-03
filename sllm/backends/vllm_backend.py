# ---------------------------------------------------------------------------- #
#  serverlessllm                                                               #
#  copyright (c) serverlessllm team 2024                                       #
#                                                                              #
#  licensed under the apache license, version 2.0 (the "license");             #
#  you may not use this file except in compliance with the license.            #
#                                                                              #
#  you may obtain a copy of the license at                                     #
#                                                                              #
#                  http://www.apache.org/licenses/LICENSE-2.0                  #
#                                                                              #
#  unless required by applicable law or agreed to in writing, software         #
#  distributed under the license is distributed on an "as is" basis,           #
#  without warranties or conditions of any kind, either express or implied.    #
#  see the license for the specific language governing permissions and         #
#  limitations under the license.                                              #
# ---------------------------------------------------------------------------- #
import asyncio
from dataclasses import fields
import gc
import inspect
import itertools
import logging
import os
import time
from typing import (
    Any,
    AsyncIterator,
    Dict,
    List,
    Optional,
    Sequence,
    Union,
    cast,
)
import uuid

import torch
from vllm import (
    AsyncEngineArgs,
    AsyncLLMEngine,
    EmbeddingRequestOutput,
    PoolingParams,
    PromptType,
    RequestOutput,
    SamplingParams,
)
from vllm.inputs import TokensPrompt

from sllm.backends.backend_utils import BackendStatus, SllmBackend

logger = logging.getLogger("ray")


def process_output(output: RequestOutput, model_name: str) -> Dict[str, Any]:
    choices: List[Dict[str, Any]] = [
        {
            "index": idx,
            "message": {
                "role": "assistant",
                "content": result.text,
            },
            "logprobs": result.logprobs,
            "finish_reason": result.finish_reason,
        }
        for idx, result in enumerate(output.outputs)
    ]

    return {
        "id": output.request_id,
        "object": "chat.completion",
        "created": (
            int(time.time())
            if output.metrics is None
            else output.metrics.arrival_time
        ),
        "model": model_name,
        "choices": choices,
        "usage": {
            "prompt_tokens": len(output.prompt_token_ids),
            "completion_tokens": sum(
                len(result.token_ids) for result in output.outputs
            ),
            "total_tokens": len(output.prompt_token_ids)
            + sum(len(result.token_ids) for result in output.outputs),
        },
    }


def process_embedding_output(
    outputs: List[EmbeddingRequestOutput], model_name: str
) -> Dict[str, Any]:
    valid_outputs = [output for output in outputs if output is not None]
    query_tokens = sum(len(output.prompt_token_ids) for output in valid_outputs)
    return {
        "object": "list",
        "data": [
            {
                "object": "embedding",
                "index": i,
                "embedding": output.outputs.embedding,
            }
            for i, output in enumerate(outputs)
        ],
        "model": model_name,
        "usage": {
            "query_tokens": query_tokens,
            "total_tokens": query_tokens,
        },
    }


class LLMEngineStatusDict:
    def __init__(self):
        self.status_dict: Dict[str, Union[RequestOutput, str]] = {}
        self.lock = asyncio.Lock()

    async def update_status(
        self, request_id: str, request_output: Union[RequestOutput, str]
    ):
        async with self.lock:
            self.status_dict[request_id] = request_output

    async def delete_request(self, request_id: str):
        async with self.lock:
            self.status_dict.pop(request_id, None)

    async def return_all_results(self) -> List[Union[RequestOutput, str]]:
        async with self.lock:
            return list(self.status_dict.values())

    async def return_all_request_ids(self) -> List[str]:
        async with self.lock:
            return list(self.status_dict.keys())

    async def request_count(self) -> int:
        async with self.lock:
            return len(self.status_dict)


# Note the GPU resource will be decided when the backend is created
class VllmBackend(SllmBackend):
    def __init__(
        self, model: str, backend_config: Optional[Dict[str, Any]] = None
    ) -> None:
        if backend_config is None:
            raise ValueError("Backend config is missing")

        self.status: BackendStatus = BackendStatus.UNINITIALIZED
        self.status_lock = asyncio.Lock()
        self.backend_config = backend_config
        self.request_trace = LLMEngineStatusDict()
        self.active_requests: Dict[str, Dict[str, Any]] = {}
        self._migrating = False
        self._request_counter = itertools.count()
        self.trace_debug = backend_config.get("trace_debug", False)
        self.enforce_eager = backend_config.get("enforce_eager", False)
        self.enable_prefix_caching = backend_config.get(
            "enable_prefix_caching", True
        )
        self.task = backend_config.get("task", "auto")

        async_engine_fields = {f.name for f in fields(AsyncEngineArgs)}
        engine_cfg = {
            k: v for k, v in backend_config.items() if k in async_engine_fields
        }

        torch_dtype = backend_config.get("torch_dtype")
        if torch_dtype is not None and "dtype" not in engine_cfg:
            engine_cfg["dtype"] = torch_dtype

        load_format = backend_config.get("load_format")
        if load_format is not None:
            engine_cfg["load_format"] = load_format
            engine_cfg["model"] = backend_config.get(
                "pretrained_model_name_or_path", model
            )
        else:
            storage_path = os.getenv(
                "STORAGE_PATH", os.path.expanduser("~/models")
            )
            engine_cfg["model"] = os.path.join(storage_path, "vllm", model)
            engine_cfg["load_format"] = "serverless_llm"

        engine_cfg["enforce_eager"] = self.enforce_eager
        engine_cfg["enable_prefix_caching"] = self.enable_prefix_caching
        if self.task in ("embed", "embedding", "classify", "score"):
            engine_cfg["runner"] = "pooling"
            engine_cfg["convert"] = (
                "embed" if self.task in ("embed", "embedding") else self.task
            )
        elif self.task in ("generate", "pooling"):
            engine_cfg["runner"] = self.task

        logger.info(f"Creating new VLLM engine with config: {engine_cfg}")
        self.engine_args = AsyncEngineArgs(**engine_cfg)
        self.engine = None

    async def init_backend(self) -> None:
        async with self.status_lock:
            if self.status != BackendStatus.UNINITIALIZED:
                return
            self.engine = AsyncLLMEngine.from_engine_args(self.engine_args)
            self.status = BackendStatus.RUNNING

    async def _abort_request(self, request_id: str) -> None:
        if self.engine is None:
            return
        res = self.engine.abort(request_id)
        if inspect.isawaitable(res):
            await res

    def _build_generation_request(self, request_data: Dict[str, Any]):
        data = dict(request_data)
        stream_opts = data.pop("stream_options", None) or {}
        include_usage = bool(stream_opts.get("include_usage", False))
        data.pop("stream", None)

        model_name: str = data.pop("model", "vllm-model")
        messages = data.pop("messages", [])
        construct_prompt = "\n".join(
            f"{message['role']}: {message['content']}"
            for message in messages
            if "content" in message
        )
        input_tokens = data.pop("input_tokens", None)
        inputs: Union[str, TokensPrompt] = data.pop("prompt", construct_prompt)
        if input_tokens is not None:
            inputs = TokensPrompt(prompt_token_ids=input_tokens)
        request_id: str = data.pop("request_id", f"chatcmpl-{uuid.uuid4()}")

        try:
            sampling_params = SamplingParams(**data)
        except Exception as e:
            return None, {"error": f"Invalid sampling parameters: {e}"}

        return (
            model_name,
            inputs,
            input_tokens,
            sampling_params,
            request_id,
            include_usage,
        ), None

    def _build_preempted_result(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        out: Optional[RequestOutput] = rec["output"]
        if out is not None and out.outputs:
            prompt_ids = list(out.prompt_token_ids or [])
            gen_ids = list(out.outputs[0].token_ids or [])
            partial_text = out.outputs[0].text
        else:
            prompt_ids = list(rec["input_tokens"] or [])
            gen_ids = []
            partial_text = ""
        return {
            "preempted": "True",
            "current_output": [prompt_ids + gen_ids],
            "completed_tokens": len(gen_ids),
            "prompt_tokens": len(prompt_ids),
            "partial_text": partial_text,
        }

    async def generate(self, request_data: Dict[str, Any]):
        async with self.status_lock:
            if self.status != BackendStatus.RUNNING:
                return {"error": "Engine is not running"}

        assert self.engine is not None
        if request_data is None:
            return {"error": "Request data is missing"}

        parsed, err = self._build_generation_request(request_data)
        if err is not None:
            return err
        model_name, inputs, input_tokens, sampling_params, request_id, _ = (
            parsed
        )

        rec: Dict[str, Any] = {
            "input_tokens": input_tokens,
            "output": None,
            "preempted": False,
        }
        self.active_requests[request_id] = rec
        await self.request_trace.update_status(request_id, "pending")
        final_output = None
        try:
            async for out in self.engine.generate(
                inputs, sampling_params, request_id
            ):
                final_output = out
                rec["output"] = out
                await self.request_trace.update_status(request_id, out)
        except asyncio.CancelledError:
            if self._migrating or rec["preempted"]:
                return self._build_preempted_result(rec)
            await self._abort_request(request_id)
            raise
        finally:
            self.active_requests.pop(request_id, None)
            if not self.trace_debug:
                await self.request_trace.delete_request(request_id)

        if self._migrating or rec["preempted"]:
            return self._build_preempted_result(rec)
        assert final_output is not None
        return process_output(final_output, model_name)

    async def generate_stream(
        self, request_data: Dict[str, Any]
    ) -> AsyncIterator[Dict[str, Any]]:
        async with self.status_lock:
            if self.status != BackendStatus.RUNNING:
                yield {"error": "Engine is not running"}
                return

        assert self.engine is not None
        if request_data is None:
            yield {"error": "Request data is missing"}
            return

        parsed, err = self._build_generation_request(request_data)
        if err is not None:
            yield err
            return
        (
            model_name,
            inputs,
            input_tokens,
            sampling_params,
            request_id,
            include_usage,
        ) = parsed

        rec: Dict[str, Any] = {
            "input_tokens": input_tokens,
            "output": None,
            "preempted": False,
        }
        self.active_requests[request_id] = rec
        await self.request_trace.update_status(request_id, "pending")
        prev_text = ""
        sent_role = False
        created = int(time.time())
        final_output = None
        try:
            async for out in self.engine.generate(
                inputs, sampling_params, request_id
            ):
                final_output = out
                rec["output"] = out
                await self.request_trace.update_status(request_id, out)
                if not out.outputs:
                    continue
                first = out.outputs[0]
                delta_text = first.text[len(prev_text) :]
                prev_text = first.text
                finish = first.finish_reason
                if not delta_text and finish is None and sent_role:
                    continue
                delta: Dict[str, Any] = {}
                if not sent_role:
                    delta["role"] = "assistant"
                    sent_role = True
                if delta_text:
                    delta["content"] = delta_text
                yield {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": finish,
                        }
                    ],
                }
        except asyncio.CancelledError:
            if self._migrating or rec["preempted"]:
                yield self._build_preempted_result(rec)
                return
            await self._abort_request(request_id)
            raise
        finally:
            self.active_requests.pop(request_id, None)
            if not self.trace_debug:
                await self.request_trace.delete_request(request_id)

        if self._migrating or rec["preempted"]:
            yield self._build_preempted_result(rec)
            return

        if include_usage and final_output is not None:
            prompt_n = len(final_output.prompt_token_ids)
            comp_n = sum(len(o.token_ids) for o in final_output.outputs)
            yield {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_n,
                    "completion_tokens": comp_n,
                    "total_tokens": prompt_n + comp_n,
                },
            }

    async def resume_generate(
        self,
        request_data: Optional[Dict[str, Any]],
        current_output: List[List[int]],
        partial_text: str = "",
        prompt_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not current_output or not current_output[0]:
            return {"error": "Missing current_output"}

        data = dict(request_data or {})
        token_ids = list(current_output[0])
        base_prompt = len(token_ids) if prompt_tokens is None else prompt_tokens
        prior_gen = max(0, len(token_ids) - base_prompt)
        model_name = data.get("model", "vllm-model")

        if data.get("max_tokens") is not None and data["max_tokens"] <= 0:
            return {
                "id": data.get("request_id", f"chatcmpl-{uuid.uuid4()}"),
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": partial_text,
                        },
                        "logprobs": None,
                        "finish_reason": "length",
                    }
                ],
                "usage": {
                    "prompt_tokens": base_prompt,
                    "completion_tokens": prior_gen,
                    "total_tokens": base_prompt + prior_gen,
                },
            }

        data["input_tokens"] = token_ids
        data.pop("messages", None)
        data.pop("prompt", None)
        result = await self.generate(data)
        if "error" in result or "preempted" in result:
            return result
        if partial_text and result.get("choices"):
            msg = result["choices"][0]["message"]
            msg["content"] = partial_text + msg["content"]
        usage = result.get("usage", {})
        new_gen = usage.get("completion_tokens", 0)
        usage["prompt_tokens"] = base_prompt
        usage["completion_tokens"] = prior_gen + new_gen
        usage["total_tokens"] = base_prompt + prior_gen + new_gen
        return result

    async def resume_generate_stream(
        self,
        request_data: Optional[Dict[str, Any]],
        current_output: List[List[int]],
        prompt_tokens: Optional[int] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        if not current_output or not current_output[0]:
            yield {"error": "Missing current_output"}
            return

        data = dict(request_data or {})
        token_ids = list(current_output[0])
        base_prompt = len(token_ids) if prompt_tokens is None else prompt_tokens
        prior_gen = max(0, len(token_ids) - base_prompt)
        model_name = data.get("model", "vllm-model")

        if data.get("max_tokens") is not None and data["max_tokens"] <= 0:
            yield {
                "id": data.get("request_id", f"chatcmpl-{uuid.uuid4()}"),
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model_name,
                "choices": [
                    {"index": 0, "delta": {}, "finish_reason": "length"}
                ],
            }
            return

        data["input_tokens"] = token_ids
        data.pop("messages", None)
        data.pop("prompt", None)
        async for chunk in self.generate_stream(data):
            usage = chunk.get("usage")
            if usage is not None:
                total_gen = prior_gen + usage.get("completion_tokens", 0)
                usage["prompt_tokens"] = base_prompt
                usage["completion_tokens"] = total_gen
                usage["total_tokens"] = base_prompt + total_gen
            yield chunk

    async def shutdown(self, migrating: bool = False):
        """Abort active requests and shutdown the backend."""
        async with self.status_lock:
            self._migrating = self._migrating or migrating
            for rec in self.active_requests.values():
                rec["preempted"] = rec["preempted"] or migrating
            if self.status == BackendStatus.DELETING:
                return
            self.status = BackendStatus.DELETING

        for request_id in list(self.active_requests):
            await self._abort_request(request_id)
        deadline = time.monotonic() + 5.0
        while self.active_requests and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        if migrating:
            await asyncio.sleep(0.05)
        if getattr(self, "engine", None) is not None:
            shutdown_fn = getattr(self.engine, "shutdown", None)
            if callable(shutdown_fn):
                res = shutdown_fn()
                if inspect.isawaitable(res):
                    await res
            del self.engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    async def stop(self) -> None:
        """Wait for all requests to finish and shutdown the backend."""
        async with self.status_lock:
            if self.status.value >= BackendStatus.STOPPING.value:
                return
            self.status = BackendStatus.STOPPING
        while self.active_requests:
            logger.info("Waiting for all requests to finish")
            await asyncio.sleep(0.1)
        logger.info("All requests finished. Shutting down the backend.")
        await self.shutdown()

    async def get_current_tokens(self) -> List[List[int]]:
        """Return a list of all ongoing request tokens."""
        async with self.status_lock:
            if self.status != BackendStatus.RUNNING:
                return []
            tokens: List[List[int]] = []
            for rec in self.active_requests.values():
                out = rec["output"]
                if out is not None and out.outputs:
                    tokens.append(
                        list(out.prompt_token_ids or [])
                        + list(out.outputs[0].token_ids or [])
                    )
                elif rec["input_tokens"] is not None:
                    tokens.append(list(rec["input_tokens"]))
            return tokens

    async def resume_kv_cache(self, request_datas: List[List[int]]) -> None:
        async with self.status_lock:
            if self.status != BackendStatus.RUNNING:
                return
        tasks = [
            self.generate({"input_tokens": request_data, "max_tokens": 1})
            for request_data in request_datas
        ]
        await asyncio.gather(*tasks)

    async def encode(self, request_data: Dict[str, Any]):
        async with self.status_lock:
            if self.status != BackendStatus.RUNNING:
                return {"error": "Engine is not running"}

        if getattr(self.engine_args, "runner", "auto") == "generate":
            return {"error": "Engine is not configured for pooling"}

        assert self.engine is not None
        if not request_data:
            return {"error": "Request data is missing"}

        pooling_params = PoolingParams()
        model_name = request_data.get("model", "vllm-model")
        query = request_data.get("input", [])
        if not query:
            return {"error": "No inputs provided"}

        if isinstance(query, str) or (
            isinstance(query, list) and isinstance(query[0], int)
        ):
            inputs = cast(Sequence[PromptType], [query])
        else:
            inputs = cast(Sequence[PromptType], query)

        async def process_input(input_data) -> List[EmbeddingRequestOutput]:
            request_id = str(next(self._request_counter))
            res = self.engine.encode(input_data, pooling_params, request_id)
            return [
                r
                if isinstance(r, EmbeddingRequestOutput)
                else EmbeddingRequestOutput.from_base(r)
                async for r in res
            ]

        raw_outputs = await asyncio.gather(
            *(process_input(input_data) for input_data in inputs),
            return_exceptions=True,
        )
        valid_outputs: List[EmbeddingRequestOutput] = []
        for output in raw_outputs:
            if isinstance(output, Exception):
                logger.error(f"Error encountered: {output}")
            else:
                valid_outputs.extend(output)

        if not valid_outputs:
            return {"error": "All inputs failed"}
        return process_embedding_output(valid_outputs, model_name)
