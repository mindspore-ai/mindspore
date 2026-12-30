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
"""Reproduce the host-side MSAdapter initialization used by the original VL test."""
from unittest.mock import patch

import torch
from msadapter.nn.modules import conv
from mindspore import DeviceCtx


def _on_host(initialize):
    """Draw the local parameter shard on CPU, then copy it to its training device."""
    def fill(tensor, *args, **kwargs):
        if tensor.device.type != "npu" or kwargs.get("generator") is not None:
            return initialize(tensor, *args, **kwargs)
        with torch.no_grad():
            with DeviceCtx("CPU"):
                host = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu")
                initialize(host, *args, **kwargs)
            tensor.copy_(host.move_to("Ascend"))
        return tensor

    return fill


def build_vl_model(model_type, config):
    """Preserve the seeded host draw order only while building this worker's VL model."""
    init = torch.nn.init
    # Conv3d keeps a reference to the adapter init module, which can differ
    # from the torch facade used by Megatron after MindSpeed imports.
    with patch.object(init, "normal_", _on_host(init.normal_)), \
            patch.object(conv.init, "kaiming_uniform_", _on_host(conv.init.kaiming_uniform_)):
        return model_type(config)
