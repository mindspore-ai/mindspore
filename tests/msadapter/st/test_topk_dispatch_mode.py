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
"""TopK cache replay must attach to the current backward graph."""
import os

import pytest
import mindspore as ms
from mindspore import msadapter as msa
import torch  # pylint: disable=wrong-import-order
from torch.utils._python_dispatch import TorchDispatchMode  # pylint: disable=wrong-import-order
from tests.mark_utils import arg_mark


class _Cache(TorchDispatchMode):
    """Model the detach and reuse contract of selective checkpointing."""

    def __init__(self):
        self.saved = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        # Exercise the private Torch contracts used by checkpoint policies.
        # pylint: disable=protected-access
        del types
        if func in self.saved:
            return self.saved.pop(func)
        result = func(*args, **kwargs)
        assert all(ret.alias_info is None for ret in func._schema.returns)
        with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
            self.saved[func] = tuple(value.detach() for value in result)
        return result


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
def test_cached_topk_replay_gradient():
    """
    Feature: Selective checkpoint replay for TopK.
    Description: Reverse the ranking at replay and reuse the detached forward outputs.
    Expectation: The cached indices direct gradients to the replay input, not the original graph.
    """
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device_id)
    device = f"npu:{device_id}"
    x = msa.tensor([[4., 3., 2., 1.]], device=device, requires_grad=True)
    y = msa.tensor([[1., 2., 3., 4.]], device=device, requires_grad=True)
    cache = _Cache()
    with cache:
        x.topk(2)
    assert torch.ops.aten.topk.default in cache.saved
    with cache:
        result = torch.topk(y, 2)
    assert not cache.saved
    assert result.values.detach().cpu().tolist() == [[4., 3.]]
    assert result.indices.cpu().tolist() == [[0, 1]]
    assert not result.indices.requires_grad
    result.values.sum().backward()
    assert y.grad.cpu().tolist() == [[1., 1., 0., 0.]]
    assert x.grad is None
