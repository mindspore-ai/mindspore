# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Verify MSAdapter reports distributed backend availability consistently."""

# Import MSAdapter first to install the Torch proxy before importing Torch.
# pylint: disable=wrong-import-order,unused-import
import mindspore.msadapter
import torch
import msadapter.distributed as msadapter_dist
from mindspore.msadapter.distributed import distributed_c10d as c10d
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_xccl_backend_is_not_available_without_process_group():
    """Report XCCL unavailable when the C distributed layer has no ProcessGroupXCCL."""
    assert c10d.is_xccl_available() is False
    assert msadapter_dist.is_xccl_available is c10d.is_xccl_available
    assert "is_xccl_available" in c10d.__all__
    assert c10d.is_backend_available("xccl") is False
    assert c10d.is_backend_available("XCCL") is False
    assert torch.distributed.is_xccl_available() is False
    assert torch.distributed.is_backend_available("xccl") is False


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_backend_availability_uses_registered_checks():
    """Route each built-in backend through its availability function, not backend_list."""
    availability_functions = {
        "gloo": c10d.is_gloo_available,
        "nccl": c10d.is_nccl_available,
        "xccl": c10d.is_xccl_available,
        "ucc": c10d.is_ucc_available,
        "mpi": c10d.is_mpi_available,
        "hccl": c10d.is_hccl_available,
    }
    for backend, availability_func in availability_functions.items():
        assert c10d.is_backend_available(backend) is availability_func()
    assert c10d.is_backend_available("undefined") is True
    assert c10d.is_backend_available("custom") is False


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_default_backend_config_skips_unavailable_xccl():
    """Do not select xpu:XCCL as a default backend when XCCL is unavailable."""
    config = c10d.BackendConfig(c10d.Backend.UNDEFINED)
    assert "xpu" not in config.get_device_backend_map()
