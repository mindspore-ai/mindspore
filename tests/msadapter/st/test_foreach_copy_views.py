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


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
@pytest.mark.parametrize("non_blocking", [False, True])
@pytest.mark.parametrize("start", [0, 1])
def test_copy_cpu_to_strided_npu_view(start, non_blocking):
    """
    Feature: MSAdapter Tensor.copy_ across devices.
    Description: Restore a CPU shard into a column slice of an NPU tensor.
    Expectation: Only the requested columns change, including when the slice starts at offset zero.
    """
    ms.set_device("Ascend", int(os.getenv("DEVICE_ID", "0")))
    source = torch.tensor([[1., 2.], [3., 4.]], device="cpu")
    target = torch.zeros((2, 4), device="npu")
    view = target[:, start:start + 2]
    assert not view.is_contiguous()
    target_ptr, view_ptr = target.data_ptr(), view.data_ptr()
    result = view.copy_(source, non_blocking=non_blocking)
    ms.runtime.synchronize()
    assert target.data_ptr() == target_ptr != 0
    assert result.data_ptr() == view.data_ptr() == view_ptr != 0
    expected = [[0., 0., 0., 0.], [0., 0., 0., 0.]]
    expected[0][start:start + 2] = [1., 2.]
    expected[1][start:start + 2] = [3., 4.]
    assert target.tolist() == expected
    assert source.tolist() == [[1., 2.], [3., 4.]]


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
@pytest.mark.parametrize("non_blocking", [False, True])
@pytest.mark.parametrize("start", [0, 2])
@pytest.mark.parametrize("strided_target", [False, True])
def test_copy_strided_cpu_view_to_npu(start: int, non_blocking: bool, strided_target: bool) -> None:
    """
    Feature: MSAdapter Tensor.copy_ across devices.
    Description: Restore either half of a CPU tensor into an NPU tensor or its middle columns.
    Expectation: Copy reads the selected columns, preserves the source and leaves neighboring columns untouched.
    """
    ms.set_device("Ascend", int(os.getenv("DEVICE_ID", "0")))
    values = [[1., 2., 3., 4.], [5., 6., 7., 8.]]
    source = torch.tensor(values, device="cpu")
    shard = source[:, start:start + 2]
    target = torch.zeros((2, 4 if strided_target else 2), device="npu")
    view = target[:, 1:3] if strided_target else target
    assert not shard.is_contiguous()
    assert view.is_contiguous() == (not strided_target)
    target_ptr, view_ptr = target.data_ptr(), view.data_ptr()
    result = view.copy_(shard, non_blocking=non_blocking)
    ms.runtime.synchronize()
    assert target.data_ptr() == target_ptr != 0
    assert result.data_ptr() == view.data_ptr() == view_ptr != 0
    expected = [row[start:start + 2] for row in values]
    if strided_target:
        expected = [[0., *row, 0.] for row in expected]
    assert target.tolist() == expected
    assert source.tolist() == values
