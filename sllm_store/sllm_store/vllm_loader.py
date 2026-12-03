# ---------------------------------------------------------------------------- #
#  ServerlessLLM                                                               #
#  Copyright (c) ServerlessLLM Team 2024                                       #
#                                                                              #
#  Licensed under the Apache License, Version 2.0 (the "License");             #
#  you may not use this file except in compliance with the License.            #
#                                                                              #
#  You may obtain a copy of the License at                                     #
#                                                                              #
#                  http://www.apache.org/licenses/LICENSE-2.0                  #
#                                                                              #
#  unless required by applicable law or agreed to in writing, software         #
#  distributed under the license is distributed on an "as is" basis,           #
#  without warranties or conditions of any kind, either express or implied.    #
#  see the license for the specific language governing permissions and         #
#  limitations under the license.                                              #
# ---------------------------------------------------------------------------- #
import collections
from contextlib import nullcontext
import gc
import os
from typing import Dict, Optional

import torch
from torch import nn
from vllm.config import LoadConfig, ModelConfig, VllmConfig
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.utils import (
    process_weights_after_loading,
)
from vllm.model_executor.utils import weights_already_processed
from vllm.utils.torch_utils import set_default_torch_dtype


class ServerlessLLMLoader(BaseModelLoader):
    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)

    def download_model(self, model_config: ModelConfig) -> None:
        pass

    def load_weights(
        self, model: nn.Module, model_config: ModelConfig
    ) -> None:
        pass

    @staticmethod
    def _filter_subtensors(
        tensors: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Drop tensors strictly contained within a larger contiguous tensor."""
        same_storage_groups = collections.defaultdict(list)
        for key, tensor in tensors.items():
            if tensor.numel():
                ptr = tensor.untyped_storage().data_ptr()
                same_storage_groups[tensor.device, ptr].append((key, tensor))

        def get_end_ptr(tensor: torch.Tensor) -> int:
            return tensor.view(-1)[-1].data_ptr() + tensor.element_size()

        result: Dict[str, torch.Tensor] = {}
        for group in same_storage_groups.values():
            for k, t in group:
                a, b = t.data_ptr(), get_end_ptr(t)
                for _, t2 in group:
                    if not t2.is_contiguous():
                        continue
                    a2, b2 = t2.data_ptr(), get_end_ptr(t2)
                    if a < a2 or b2 < b:
                        continue
                    if a2 < a or b < b2 or not t.is_contiguous():
                        break
                else:
                    result[k] = t
        return result

    def load_model(
        self,
        vllm_config: VllmConfig,
        model_config: Optional[ModelConfig] = None,
        prefix: str = "",
    ) -> nn.Module:
        from vllm.distributed import get_tensor_model_parallel_rank

        from sllm_store.torch import load_dict

        model_config = model_config or vllm_config.model_config
        device_config = vllm_config.device_config
        load_device = (
            device_config.device
            if self.load_config.device is None
            else self.load_config.device
        )
        target_device = torch.device(load_device)
        device_id = target_device.index
        if device_id is None:
            device_id = (
                torch.cuda.current_device()
                if target_device.type == "cuda"
                else 0
            )

        local_dir = model_config.model_weights or model_config.model
        assert os.path.isdir(local_dir), f"Model dir not found: {local_dir}"
        rank = get_tensor_model_parallel_rank()
        local_rank_path = os.path.normpath(
            os.path.join(local_dir, f"rank_{rank}")
        )
        storage_path = os.path.normpath(
            os.getenv("STORAGE_PATH", os.path.expanduser("~/models"))
        )
        if local_rank_path.startswith(storage_path):
            model_path = local_rank_path[len(storage_path) :].lstrip(os.sep)
        else:
            model_path = local_rank_path

        with set_default_torch_dtype(model_config.dtype):
            with torch.device("cpu"):
                model = self.create_model(
                    vllm_config=vllm_config,
                    model_config=model_config,
                    prefix=prefix,
                ).eval()

            for param in model.parameters():
                param.data = torch.empty(0)
            gc.collect()

            sllm_state_dict = load_dict(model_path, {"": device_id})
            modules = dict(model.named_modules(remove_duplicate=False))
            for key, tensor in sllm_state_dict.items():
                mod_name, _, leaf = key.rpartition(".")
                mod = modules[mod_name]
                if mod._parameters.get(leaf) is not None:
                    mod._parameters[leaf].data = tensor
                elif leaf in mod._buffers:
                    mod._buffers[leaf] = tensor
                else:
                    mod.register_parameter(
                        leaf, nn.Parameter(tensor, requires_grad=False)
                    )

            for mod in modules.values():
                for leaf, buf in list(mod._buffers.items()):
                    if buf is not None and buf.device != target_device:
                        mod._buffers[leaf] = buf.to(target_device)

            pre_processed = all(
                getattr(
                    getattr(m, "quant_method", None),
                    "supports_pre_processed_weights",
                    True,
                )
                for m in model.modules()
            )
            ctx = (
                weights_already_processed()
                if pre_processed
                else nullcontext()
            )
            with ctx:
                process_weights_after_loading(
                    model, model_config, target_device
                )

        return model

    @staticmethod
    def save_model(
        model: nn.Module,
        path: str,
        pattern: Optional[str] = None,
        max_size: Optional[int] = None,
    ) -> None:
        from vllm.distributed import get_tensor_model_parallel_rank

        from sllm_store.torch import save_dict

        rank = get_tensor_model_parallel_rank()
        filtered = ServerlessLLMLoader._filter_subtensors(model.state_dict())
        memo = {}
        state_dict: Dict[str, torch.Tensor] = {}
        for key, tensor in filtered.items():
            sig = (
                tensor.untyped_storage().data_ptr(),
                tensor.storage_offset(),
                tuple(tensor.shape),
                tuple(tensor.stride()),
                tensor.dtype,
            )
            if sig not in memo:
                memo[sig] = tensor.detach().cpu().contiguous()
            state_dict[key] = memo[sig]

        save_path = os.path.join(path, f"rank_{rank}")
        os.makedirs(save_path, exist_ok=True)
        save_dict(state_dict, save_path)


class ServerlessLLMWorkerExtension:
    def save_serverless_llm_state(
        self,
        path: str,
        pattern: Optional[str] = None,
        max_size: Optional[int] = None,
    ) -> None:
        ServerlessLLMLoader.save_model(
            self.model_runner.model,
            path,
            pattern=pattern,
            max_size=max_size,
        )


def register() -> None:
    register_model_loader("serverless_llm")(ServerlessLLMLoader)
