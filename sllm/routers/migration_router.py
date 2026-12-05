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
from typing import Dict, Optional

import ray

from sllm.inference_instance import start_instance
from sllm.logger import init_logger
from sllm.routers.roundrobin_router import RoundRobinRouter
from sllm.utils import InstanceHandle, InstanceStatus

logger = init_logger(__name__)


class MigrationRouter(RoundRobinRouter):
    def __init__(
        self,
        model_name: str,
        resource_requirements: Dict[str, int],
        backend: str,
        backend_config: Dict,
        router_config: Dict,
        enable_lora: bool = False,
        lora_adapters: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(
            model_name,
            resource_requirements,
            backend,
            backend_config,
            router_config,
            enable_lora,
            lora_adapters,
        )
        self.migration_record = {}
        self.migration_delta = self.router_config.get("migration_delta", 20)

    def _resolve_target(self, instance_id: str):
        target_id = self.migration_record.get(instance_id)
        while target_id in self.migration_record:
            target_id = self.migration_record[target_id]
        if not target_id:
            return None, None
        return target_id, self.ready_inference_instances.get(target_id)

    def _prepare_resume(self, request_data: dict, preempted: dict) -> dict:
        req = dict(request_data)
        if "max_tokens" in req:
            req["max_tokens"] = max(
                0, req["max_tokens"] - preempted.get("completed_tokens", 0)
            )
        return req

    async def inference(self, request_data: dict, action: str):
        async with self.running_lock:
            if not self.running:
                return {"error": "Instance stopped"}

        async with self.request_count_lock:
            self.request_count += 1
        async with self.idle_time_lock:
            self.idle_time = 0

        instance_allocation = self.loop.create_future()
        await self.request_queue.put(instance_allocation)
        logger.info(f"Enqueued request for model {self.model_name}")

        instance_id = await instance_allocation
        async with self.instance_management_lock:
            if instance_id not in self.ready_inference_instances:
                async with self.request_count_lock:
                    self.request_count -= 1
                logger.error(f"Instance {instance_id} not found")
                return {"error": "Instance not found"}
            instance = self.ready_inference_instances[instance_id]

        req = dict(request_data)
        try:
            if action == "generate":
                result = await instance.backend_instance.generate.remote(
                    request_data=req
                )
                if isinstance(result, dict) and "preempted" in result:
                    target_id, target_instance = self._resolve_target(
                        instance_id
                    )
                    if target_instance is None:
                        logger.error(
                            f"No target instance found for {instance_id}"
                        )
                        return {"error": "No target instance found"}
                    logger.info(
                        f"Resuming request on target instance: {target_id}"
                    )
                    resumed_req = self._prepare_resume(req, result)
                    kwargs = {
                        "request_data": resumed_req,
                        "current_output": result["current_output"],
                    }
                    if self.backend == "vllm":
                        kwargs["partial_text"] = result.get("partial_text", "")
                        kwargs["prompt_tokens"] = result.get("prompt_tokens")
                    await target_instance.add_requests(1)
                    try:
                        result = await (
                            target_instance.backend_instance.resume_generate.remote(  # noqa: E501
                                **kwargs
                            )
                        )
                    finally:
                        await target_instance.add_requests(-1)
            elif action == "encode":
                result = await instance.backend_instance.encode.remote(
                    request_data=req
                )
            else:
                result = {"error": "Invalid action"}
        finally:
            await instance.add_requests(-1)
            async with self.request_count_lock:
                self.request_count -= 1
        return result

    async def inference_stream(self, request_data: dict, action: str):
        async with self.running_lock:
            if not self.running:
                yield {"error": "Instance stopped"}
                return

        if action != "generate":
            yield {"error": "Streaming is only supported for generate"}
            return

        async with self.request_count_lock:
            self.request_count += 1
        async with self.idle_time_lock:
            self.idle_time = 0

        instance_allocation = self.loop.create_future()
        await self.request_queue.put(instance_allocation)
        instance_id = await instance_allocation
        async with self.instance_management_lock:
            if instance_id not in self.ready_inference_instances:
                async with self.request_count_lock:
                    self.request_count -= 1
                yield {"error": "Instance not found"}
                return
            instance = self.ready_inference_instances[instance_id]

        req = dict(request_data)
        preempted = None
        try:
            async for ref in instance.backend_instance.generate_stream.remote(
                request_data=req
            ):
                chunk = await ref
                if isinstance(chunk, dict) and "preempted" in chunk:
                    preempted = chunk
                    break
                yield chunk
        finally:
            await instance.add_requests(-1)

        try:
            if preempted is not None:
                target_id, target_instance = self._resolve_target(instance_id)
                if target_instance is None:
                    yield {"error": "No target instance found"}
                    return
                logger.info(f"Resuming stream on target instance: {target_id}")
                resumed_req = self._prepare_resume(req, preempted)
                await target_instance.add_requests(1)
                try:
                    async for ref in (
                        target_instance.backend_instance.resume_generate_stream.remote(  # noqa: E501
                            request_data=resumed_req,
                            current_output=preempted["current_output"],
                            prompt_tokens=preempted.get("prompt_tokens"),
                        )
                    ):
                        yield await ref
                finally:
                    await target_instance.add_requests(-1)
        finally:
            async with self.request_count_lock:
                self.request_count -= 1

    async def execute_migration_plan(self, migration_plan):
        logger.info(f"Executing migration plan: {migration_plan}")
        async with self.running_lock:
            if not self.running:
                return None
        source_instance = migration_plan.source_instance
        source_instance_id = source_instance.instance_id
        target_node_id = migration_plan.target_node_id
        startup_config = {
            "num_cpus": self.resource_requirements["num_cpus"],
            "num_gpus": self.resource_requirements["num_gpus"],
            "resources": {
                "worker_node": 0.1,
                f"worker_id_{target_node_id}": 0.1,
            },
        }
        logger.info(f"Startup config: {startup_config}, {self.backend_config}")

        instance_id = self._new_instance_id()
        task = asyncio.current_task()
        if task is not None:
            self.instance_start_tasks[instance_id] = task
            task.add_done_callback(
                lambda _, iid=instance_id: self.instance_start_tasks.pop(
                    iid, None
                )
            )
        target_instance = InstanceHandle(
            instance_id=instance_id,
            max_queue_length=10,
            num_gpu=self.resource_requirements["num_gpus"],
        )

        ret = await self.model_loading_scheduler.mark_resource.remote(
            self.model_name, instance_id, target_node_id
        )
        if not ret:
            logger.error(
                f"Failed to mark resource for instance {instance_id} "
                f"for model {self.model_name}"
            )
            return None

        async def _cleanup_target():
            target_instance.ready = False
            if target_instance.backend_instance is not None:
                await target_instance.backend_instance.shutdown.remote()
                ray.kill(target_instance.backend_instance)
            await self.model_loading_scheduler.deallocate_resource.remote(
                self.model_name, instance_id, self.resource_requirements
            )

        await start_instance.options(
            resources={
                "worker_node": 0.1,
                f"worker_id_{target_node_id}": 0.1,
            }
        ).remote(
            instance_id,
            self.backend,
            self.model_name,
            self.backend_config,
            startup_config,
        )
        target_instance.backend_instance = ray.get_actor(instance_id)
        async with target_instance.lock:
            target_instance.ready = True
            target_instance.node_id = target_node_id
        await target_instance.backend_instance.init_backend.remote()

        if source_instance_id not in self.ready_inference_instances:
            logger.info(f"Instance {source_instance_id} not found")
            await _cleanup_target()
            return None
        source_instance = self.ready_inference_instances[source_instance_id]
        async with source_instance.lock:
            source_instance.migrating = True

        try:
            migration_iter = 0
            n_previous_tokens = 0
            while True:
                logger.info(f"Migration iteration {migration_iter}")
                current_tokens = (
                    await source_instance.backend_instance.get_current_tokens.remote()  # noqa: E501
                )
                if not current_tokens:
                    logger.info("No tokens found")
                    break
                n_current_tokens = len(current_tokens[0])
                n_delta_tokens = n_current_tokens - n_previous_tokens
                logger.info(
                    f"Number of tokens: {n_current_tokens}, "
                    f"delta: {n_delta_tokens}"
                )
                n_previous_tokens = n_current_tokens
                if n_delta_tokens <= self.migration_delta:
                    logger.info(
                        "Migration completed: remained "
                        f"{n_delta_tokens} tokens"
                    )
                    break
                await target_instance.backend_instance.resume_kv_cache.remote(
                    current_tokens
                )
                migration_iter += 1

            async with self.instance_management_lock:
                if not self.running:
                    raise RuntimeError("router shut down during migration")
                if source_instance_id not in self.ready_inference_instances:
                    logger.error(f"Instance {source_instance_id} not found")
                    await _cleanup_target()
                    return None
                _ = self.ready_inference_instances.pop(source_instance_id)
                async with source_instance.lock:
                    source_instance.status = False
                self.ready_inference_instances[instance_id] = target_instance
                self.migration_record[source_instance_id] = instance_id
        except Exception:
            async with source_instance.lock:
                source_instance.migrating = False
            await _cleanup_target()
            raise

        if self.backend == "vllm":
            await source_instance.backend_instance.shutdown.remote(
                migrating=True
            )
        else:
            await source_instance.backend_instance.shutdown.remote()
        ray.kill(source_instance.backend_instance)
        await self.model_loading_scheduler.deallocate_resource.remote(
            self.model_name, source_instance_id, self.resource_requirements
        )
        return instance_id

    async def get_instance_status(self, instance_id: str) -> InstanceStatus:
        logger.info(f"Getting status for instance: {instance_id}")
        async with self.instance_management_lock:
            if instance_id not in self.ready_inference_instances:
                logger.info(f"Instance {instance_id} not found")
                return None
            instance = self.ready_inference_instances[instance_id]
            instance_status = await instance.get_status()
            instance_status.model_name = self.model_name
            current_tokens = (
                await instance.backend_instance.get_current_tokens.remote()
            )
            instance_status.num_current_tokens = (
                len(current_tokens[0]) if current_tokens else 0
            )
            return instance_status

    async def fine_tuning(self, request_data: dict):
        raise NotImplementedError(
            "Fine-tuning is only applicable on roundrobin router"
        )
