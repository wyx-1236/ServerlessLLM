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
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sllm.store_manager import StoreManager


@pytest.mark.asyncio
async def test_download_vllm_model_skips_gpu_when_exported():
    exists_remote = MagicMock()
    exists_remote.options.return_value.remote = AsyncMock(return_value=True)
    with (
        patch("sllm.store_manager.vllm_model_exists", exists_remote),
        patch("sllm.store_manager.ray.remote") as ray_remote,
    ):
        await StoreManager().download_vllm_model("m", "/p", "0", 1, 1, "auto")

    exists_remote.options.assert_called_once()
    ray_remote.assert_not_called()
