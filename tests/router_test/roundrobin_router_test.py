# ---------------------------------------------------------------------------- #
#  serverlessllm                                                               #
#  copyright (c) serverlessllm team 2024                                       #
#                                                                              #
#  licensed under the apache license, version 2.0 (the "license");             #
#  you may not use this file except in compliance with the license.            #
#  You may obtain a copy of the License at                                     #
#                                                                              #
#                  http://www.apache.org/licenses/LICENSE-2.0                  #
#                                                                              #
#  unless required by applicable law or agreed to in writing, software         #
#  distributed under the license is distributed on an "AS IS" BASIS,           #
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.    #
#  see the license for the specific language governing permissions and         #
#  limitations under the license.                                              #
# ---------------------------------------------------------------------------- #
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sllm.routers.migration_router import MigrationRouter
from sllm.routers.roundrobin_router import RoundRobinRouter
from sllm.utils import InstanceHandle

RESOURCES = {"num_cpus": 1, "num_gpus": 1}


def make_router():
    return RoundRobinRouter("test-model", RESOURCES, "vllm", {}, {})


@pytest.mark.asyncio
async def test_migration_router_accepts_controller_args():
    router = MigrationRouter(
        "test-model", RESOURCES, "vllm", {}, {}, True, {"a": "/tmp/a"}
    )
    assert router.enable_lora is True
    assert router.loaded_lora_adapters == {"a": "/tmp/a"}
    assert router.migration_delta == 20


@pytest.mark.asyncio
async def test_shutdown_releases_queued_request():
    router = make_router()
    router.running = True
    task = asyncio.create_task(router.inference({}, "generate"))
    await asyncio.sleep(0.05)
    assert router.request_count == 1
    await router.shutdown()
    result = await asyncio.wait_for(task, timeout=2)
    assert result == {"error": "Instance not found"}
    assert router.request_count == 0


@pytest.mark.asyncio
async def test_shutdown_releases_request_held_by_load_balancer():
    router = make_router()
    with (
        patch(
            "sllm.routers.roundrobin_router.ray.get_actor",
            return_value=MagicMock(),
        ),
        patch.object(RoundRobinRouter, "_create_instance", new=AsyncMock()),
    ):
        await router.start(
            {"min_instances": 0, "max_instances": 1, "target": 1}
        )
        task = asyncio.create_task(router.inference({}, "generate"))
        await asyncio.sleep(0.1)
        assert router.request_queue.empty()
        await router.shutdown()
        result = await asyncio.wait_for(task, timeout=2)
    assert result == {"error": "Instance not found"}
    assert router.request_count == 0
    assert router.auto_scaler.done()
    assert router.load_balancer.done()


@pytest.mark.asyncio
async def test_shutdown_cleans_up_instance_still_starting():
    router = make_router()
    router.running = True
    router.auto_scaling_config = {"metric": "concurrency", "target": 1}
    scheduler = MagicMock()
    scheduler.allocate_resource.remote = AsyncMock(return_value="0")
    scheduler.deallocate_resource.remote = AsyncMock(return_value=True)
    router.model_loading_scheduler = scheduler

    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_start(*args, **kwargs):
        started.set()
        await release.wait()

    start_remote = MagicMock()
    start_remote.options.return_value.remote = AsyncMock(side_effect=slow_start)
    backend = MagicMock()
    backend.init_backend.remote = AsyncMock()
    backend.shutdown.remote = AsyncMock()

    with (
        patch("sllm.routers.roundrobin_router.start_instance", start_remote),
        patch(
            "sllm.routers.roundrobin_router.ray.get_actor",
            return_value=backend,
        ),
        patch("sllm.routers.roundrobin_router.ray.kill") as kill,
    ):
        instance_id = await router._create_instance()
        await asyncio.wait_for(started.wait(), timeout=2)
        shutdown_task = asyncio.create_task(router.shutdown())
        await asyncio.sleep(0.05)
        assert not shutdown_task.done()
        release.set()
        deleted = await asyncio.wait_for(shutdown_task, timeout=2)

    assert deleted == []
    assert router.ready_inference_instances == {}
    assert router.starting_inference_instances == {}
    assert router.instance_start_tasks == {}
    backend.shutdown.remote.assert_awaited_once()
    kill.assert_called_once_with(backend)
    scheduler.deallocate_resource.remote.assert_awaited_once_with(
        "test-model", instance_id, RESOURCES
    )


@pytest.mark.asyncio
async def test_start_instance_releases_allocation_after_shutdown():
    router = make_router()
    router.running = True
    router.auto_scaling_config = {"metric": "concurrency", "target": 1}

    async def allocate_then_stop(*args, **kwargs):
        router.running = False
        return "0"

    scheduler = MagicMock()
    scheduler.allocate_resource.remote = AsyncMock(
        side_effect=allocate_then_stop
    )
    scheduler.deallocate_resource.remote = AsyncMock(return_value=True)
    router.model_loading_scheduler = scheduler

    start_remote = MagicMock()
    with patch("sllm.routers.roundrobin_router.start_instance", start_remote):
        instance_id = await router._create_instance()
        tasks = list(router.instance_start_tasks.values())
        await asyncio.gather(*tasks)

    scheduler.deallocate_resource.remote.assert_awaited_once_with(
        "test-model", instance_id, RESOURCES
    )
    start_remote.options.assert_not_called()
    assert router.starting_inference_instances == {}
    assert router.ready_inference_instances == {}


@pytest.mark.asyncio
async def test_lora_not_found_releases_request_slot():
    router = RoundRobinRouter("test-model", RESOURCES, "vllm", {}, {}, True, {})
    router.running = True
    instance = MagicMock(add_requests=AsyncMock())
    router.ready_inference_instances["i"] = instance

    task = asyncio.create_task(
        router.inference({"lora_adapter_name": "x"}, "generate")
    )
    fut = await router.request_queue.get()
    fut.set_result("i")
    result = await asyncio.wait_for(task, timeout=2)

    assert result == {"error": "Lora adapter x not found"}
    assert router.request_count == 0
    instance.add_requests.assert_awaited_once_with(-1)


@pytest.mark.asyncio
async def test_migration_aborts_when_router_shut_down():
    router = MigrationRouter("test-model", RESOURCES, "vllm", {}, {})
    router.running = True
    scheduler = MagicMock()
    scheduler.mark_resource.remote = AsyncMock(return_value=True)
    scheduler.deallocate_resource.remote = AsyncMock(return_value=True)
    router.model_loading_scheduler = scheduler

    async def poll_then_stop():
        router.running = False
        return []

    src_backend = MagicMock()
    src_backend.get_current_tokens.remote = AsyncMock(
        side_effect=poll_then_stop
    )
    src_handle = InstanceHandle(
        instance_id="src", max_queue_length=1, num_gpu=1
    )
    src_handle.backend_instance = src_backend
    router.ready_inference_instances["src"] = src_handle

    target_backend = MagicMock()
    target_backend.init_backend.remote = AsyncMock()
    target_backend.shutdown.remote = AsyncMock()
    start_remote = MagicMock()
    start_remote.options.return_value.remote = AsyncMock()

    plan = SimpleNamespace(
        target_node_id="1",
        source_instance=SimpleNamespace(instance_id="src"),
    )
    with (
        patch("sllm.routers.migration_router.start_instance", start_remote),
        patch(
            "sllm.routers.migration_router.ray.get_actor",
            return_value=target_backend,
        ),
        patch("sllm.routers.migration_router.ray.kill") as kill,
    ):
        task = asyncio.create_task(router.execute_migration_plan(plan))
        with pytest.raises(RuntimeError):
            await task
        await asyncio.sleep(0)

    assert list(router.ready_inference_instances) == ["src"]
    assert src_handle.migrating is False
    target_backend.shutdown.remote.assert_awaited_once()
    kill.assert_called_once_with(target_backend)
    scheduler.deallocate_resource.remote.assert_awaited_once()
    assert router.instance_start_tasks == {}
