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
"""Ascend regression tests for MSAdapter boolean mask assignment."""
import numpy as np
import pytest

from mindspore import msadapter as torch
from tests.mark_utils import arg_mark


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
@pytest.mark.parametrize("layout", ["row", "expanded", "dense"])
@pytest.mark.parametrize("value", [0.0, -2, True])
def test_masked_scalar_assignment(layout, value):
    """
    Feature: Assign Python scalars through an NPU boolean mask.
    Description: Compare row, expanded and contiguous masks against an independent host reference.
    Expectation: Only the selected rows change and the destination dtype is preserved.
    """
    reference = np.arange(12, dtype=np.float32).reshape(4, 3)
    target = torch.tensor(reference.copy(), dtype=torch.float32, device="npu")
    mask = torch.tensor([False, True, False, True], dtype=torch.bool, device="npu")
    if layout != "row":
        mask = mask.unsqueeze(-1).expand_as(target)
        if layout == "dense":
            mask = mask.contiguous()
    target[mask] = value
    reference[[1, 3]] = value
    assert target.dtype == torch.float32
    np.testing.assert_array_equal(target.asnumpy(), reference)


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
def test_masked_assignment_empty_index_and_tensor_value():
    """
    Feature: Preserve existing mask assignment behavior.
    Description: Assign to an empty selection, then write a device tensor through a nonempty mask.
    Expectation: The empty index is a no-op and the tensor assignment updates one entry.
    """
    target = torch.ones(3, device="npu", dtype=torch.float32)
    target[torch.empty(0, dtype=torch.bool, device="npu")] = 2.0
    np.testing.assert_array_equal(target.asnumpy(), [1, 1, 1])
    mask = torch.tensor([True, False, False], dtype=torch.bool, device="npu")
    target[mask] = torch.tensor(4.0, dtype=target.dtype, device=target.device)
    np.testing.assert_array_equal(target.asnumpy(), [4, 1, 1])


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
def test_scalar_assignment_with_slice_index():
    """
    Feature: Assign a Python scalar through an NPU slice.
    Description: Write True into a column slice of an NPU boolean tensor.
    Expectation: Only the selected column changes, matching the host reference.
    """
    starts = torch.zeros((2, 4), dtype=torch.bool, device="npu")
    starts[:, 0] = True
    expected = np.zeros((2, 4), dtype=bool)
    expected[:, 0] = True
    np.testing.assert_array_equal(starts.asnumpy(), expected)


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
def test_scalar_assignment_with_integer_index():
    """
    Feature: Assign a Python scalar through an NPU integer index.
    Description: Write a Python number into a single element of an NPU tensor.
    Expectation: The selected element changes and the destination dtype is preserved.
    """
    target = torch.zeros((3,), dtype=torch.float32, device="npu")
    target[1] = -2
    np.testing.assert_array_equal(target.asnumpy(), np.array([0.0, -2.0, 0.0], dtype=np.float32))
