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
from typing import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch
from vllm import (
    CompletionOutput,
    PoolingOutput,
    PoolingRequestOutput,
    RequestOutput,
)

from sllm.backends.vllm_backend import BackendStatus, VllmBackend


@pytest.fixture
def model_name():
    return "test-model"


@pytest.fixture
def backend_config():
    return {
        "pretrained_model_name_or_path": "test-model",
        "trace_debug": False,
        "load_format": "sharded_state",
        "torch_dtype": None,
    }


async def generate(
    inputs, sampling_params, request_id
) -> AsyncIterator[RequestOutput]:
    prompt = inputs
    tokens = (1, 2, 3)

    yield RequestOutput(
        request_id,
        prompt,
        tokens,
        None,
        [CompletionOutput(0, "test", (4,), 0.5, None)],
        False,
    )
    await asyncio.sleep(0.05)
    yield RequestOutput(
        request_id,
        prompt,
        tokens,
        None,
        [CompletionOutput(0, "test output", (4, 5), 0.5, None)],
        False,
    )
    await asyncio.sleep(0.05)
    yield RequestOutput(
        request_id,
        prompt,
        tokens,
        None,
        [CompletionOutput(0, "test output result", (4, 5, 6), 0.5, "stop")],
        True,
    )


async def encode(
    inputs, pooling_params, request_id
) -> AsyncIterator[PoolingRequestOutput]:
    yield PoolingRequestOutput(
        request_id=request_id,
        outputs=PoolingOutput(data=torch.tensor([0.1, 0.2, 0.3])),
        prompt_token_ids=[101, 102, 103],
        num_cached_tokens=0,
        finished=True,
    )


@pytest.fixture
def async_llm_engine():
    engine = MagicMock()
    engine.abort = AsyncMock()
    engine.shutdown = MagicMock()
    engine.generate.side_effect = generate
    engine.encode.side_effect = encode
    return engine


@pytest.fixture
def vllm_backend(model_name, backend_config, async_llm_engine):
    with patch(
        "sllm.backends.vllm_backend.AsyncLLMEngine.from_engine_args",
        return_value=async_llm_engine,
    ):
        yield VllmBackend(model_name, backend_config)


def test_init_and_pooling_config(model_name, backend_config):
    cfg = dict(backend_config)
    cfg["task"] = "embedding"
    cfg["torch_dtype"] = "bfloat16"
    backend = VllmBackend(model_name, cfg)
    assert backend.status == BackendStatus.UNINITIALIZED
    assert backend.engine_args.runner == "pooling"
    assert backend.engine_args.convert == "embed"


@pytest.mark.asyncio
async def test_init_backend(vllm_backend, async_llm_engine):
    with patch(
        "sllm.backends.vllm_backend.AsyncLLMEngine.from_engine_args",
        return_value=async_llm_engine,
    ):
        await vllm_backend.init_backend()
    assert vllm_backend.status == BackendStatus.RUNNING


@pytest.mark.asyncio
async def test_generate_without_init(vllm_backend):
    response = await vllm_backend.generate(
        {"model": "test-model", "prompt": "user: Hello"}
    )
    assert "error" in response


@pytest.mark.asyncio
async def test_generate_non_mutating(vllm_backend, async_llm_engine):
    request_data = {
        "model": "test-model",
        "prompt": "user: Hello",
        "request_id": "test-request-id",
        "stream": False,
        "stream_options": {"include_usage": False},
        "max_tokens": 16,
    }
    snapshot = dict(request_data)
    with patch(
        "sllm.backends.vllm_backend.AsyncLLMEngine.from_engine_args",
        return_value=async_llm_engine,
    ):
        await vllm_backend.init_backend()
    response = await vllm_backend.generate(request_data)
    assert request_data == snapshot
    assert response["id"] == "test-request-id"
    assert response["choices"][0]["message"]["content"] == "test output result"


@pytest.mark.asyncio
async def test_generate_stream_chunks(vllm_backend, async_llm_engine):
    with patch(
        "sllm.backends.vllm_backend.AsyncLLMEngine.from_engine_args",
        return_value=async_llm_engine,
    ):
        await vllm_backend.init_backend()
    chunks = [
        chunk
        async for chunk in vllm_backend.generate_stream(
            {
                "model": "test-model",
                "prompt": "Hi",
                "stream": True,
                "stream_options": {"include_usage": True},
            }
        )
    ]
    text = "".join(
        c["choices"][0]["delta"].get("content", "")
        for c in chunks
        if c["choices"]
    )
    assert text == "test output result"
    assert chunks[-1]["usage"]["total_tokens"] == 6


@pytest.mark.asyncio
async def test_shutdown_migrating_and_resume(
    model_name, backend_config, async_llm_engine
):
    gate = asyncio.Event()

    async def slow_gen(inputs, sampling_params, request_id):
        yield RequestOutput(
            request_id,
            inputs,
            (1, 2, 3),
            None,
            [CompletionOutput(0, "partial", (4, 5), 0.5, None)],
            False,
        )
        await gate.wait()

    async def release_abort(request_id):
        gate.set()

    async_llm_engine.generate.side_effect = slow_gen
    async_llm_engine.abort.side_effect = release_abort

    backend = VllmBackend(model_name, backend_config)
    with patch(
        "sllm.backends.vllm_backend.AsyncLLMEngine.from_engine_args",
        return_value=async_llm_engine,
    ):
        await backend.init_backend()

    req = {"model": model_name, "prompt": "Hi", "max_tokens": 5}
    task = asyncio.create_task(backend.generate(req))
    await asyncio.sleep(0.02)
    tokens = await backend.get_current_tokens()
    assert tokens == [[1, 2, 3, 4, 5]]

    await backend.shutdown(migrating=True)
    preempted = await task
    assert backend.status == BackendStatus.DELETING
    async_llm_engine.shutdown.assert_called_once()
    assert preempted["preempted"] == "True"
    assert preempted["current_output"] == [[1, 2, 3, 4, 5]]
    assert preempted["completed_tokens"] == 2
    assert preempted["partial_text"] == "partial"

    dst_engine = MagicMock()
    dst_engine.abort = AsyncMock()
    dst_engine.shutdown = MagicMock()

    async def tail_gen(inputs, sampling_params, request_id):
        yield RequestOutput(
            request_id,
            inputs,
            (1, 2, 3, 4, 5),
            None,
            [CompletionOutput(0, " tail", (6, 7), 0.5, "stop")],
            True,
        )

    dst_engine.generate.side_effect = tail_gen
    dst = VllmBackend(model_name, backend_config)
    with patch(
        "sllm.backends.vllm_backend.AsyncLLMEngine.from_engine_args",
        return_value=dst_engine,
    ):
        await dst.init_backend()

    resumed = await dst.resume_generate(
        {"model": model_name, "max_tokens": 3},
        preempted["current_output"],
        partial_text=preempted["partial_text"],
        prompt_tokens=preempted["prompt_tokens"],
    )
    assert resumed["choices"][0]["message"]["content"] == "partial tail"
    assert resumed["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 4,
        "total_tokens": 7,
    }


@pytest.mark.asyncio
async def test_stop_and_cancel_cleanup(vllm_backend, async_llm_engine):
    with patch(
        "sllm.backends.vllm_backend.AsyncLLMEngine.from_engine_args",
        return_value=async_llm_engine,
    ):
        await vllm_backend.init_backend()

    async def hanging_gen(inputs, sampling_params, request_id):
        yield RequestOutput(
            request_id,
            inputs,
            (1, 2),
            None,
            [CompletionOutput(0, "a", (3,), 0.5, None)],
            False,
        )
        await asyncio.sleep(10)

    async_llm_engine.generate.side_effect = hanging_gen
    task = asyncio.create_task(
        vllm_backend.generate(
            {"model": "t", "prompt": "Hi", "request_id": "c1"}
        )
    )
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    async_llm_engine.abort.assert_awaited_with("c1")
    assert not vllm_backend.active_requests

    await vllm_backend.stop()
    assert vllm_backend.status == BackendStatus.DELETING


@pytest.mark.asyncio
async def test_resume_kv_cache_and_encode(
    model_name, backend_config, async_llm_engine
):
    backend = VllmBackend(model_name, backend_config)
    with patch(
        "sllm.backends.vllm_backend.AsyncLLMEngine.from_engine_args",
        return_value=async_llm_engine,
    ):
        await backend.init_backend()

    with patch.object(backend, "generate", new_callable=AsyncMock) as mock_gen:
        await backend.resume_kv_cache([[1, 2, 3], [4, 5, 6]])
        assert mock_gen.call_count == 2

    res = await backend.encode(
        {"model": model_name, "input": "Hi, how are you?"}
    )
    assert "error" not in res
    assert len(res["data"]) == 1
    assert res["data"][0]["embedding"] == pytest.approx([0.1, 0.2, 0.3])

    zero_budget = await backend.resume_generate(
        {"model": model_name, "max_tokens": 0},
        [[1, 2, 3, 4]],
        partial_text="done",
        prompt_tokens=3,
    )
    assert zero_budget["choices"][0]["message"]["content"] == "done"
    assert zero_budget["usage"]["completion_tokens"] == 1
