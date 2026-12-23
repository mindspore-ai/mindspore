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
"""Ascend regression for packing local shards and unpacking checkpoint views."""

import os

import pytest
import mindspore as ms
from mindspore import msadapter as msa
import torch  # pylint: disable=wrong-import-order  # Activate the Adapter proxy before importing torch.
from tests.mark_utils import arg_mark


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
@pytest.mark.parametrize("non_blocking", [False, True])
def test_foreach_copy_shard_views(non_blocking):
    """
    Feature: In-place foreach copy through MSAdapter.
    Description: Pack two shards into a nonzero-rank slice, then copy its views into separate buffers.
    Expectation: Copy preserves both containers, updates the base storage and leaves the other rank untouched.
    """
    # pylint: disable=protected-access
    ms.set_device("Ascend", int(os.getenv("DEVICE_ID", "0")))
    sources = [torch.tensor([1., 2.], device="npu"), torch.tensor([3.], device="npu")]
    buffer = torch.zeros(6, device="npu")
    views = torch.split(buffer.narrow(0, 3, 3), [2, 1])
    targets = [torch.zeros(2, device="npu"), torch.zeros(1, device="npu")]
    original = tuple(targets)
    with torch.no_grad():
        assert torch._foreach_copy_(views, sources, non_blocking=non_blocking) is views
        assert msa._foreach_copy_(targets, views, non_blocking) is targets
    ms.runtime.synchronize()
    assert buffer.tolist() == [0., 0., 0., 1., 2., 3.]
    assert all(dst is before for dst, before in zip(targets, original))
    assert [dst.tolist() for dst in targets] == [[1., 2.], [3.]]
