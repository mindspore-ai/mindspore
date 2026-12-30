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
"""Ascend tests for boolean indexing, masked gradients and device placement."""
import os

import pytest

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@pytest.fixture(name="device", scope="module")
def ascend_device():
    """Select the assigned card before constructing tensors."""
    card = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", card)
    return f"npu:{card}"


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_boolean_mask_assignment(device):
    """
    Feature: Boolean assignment on Ascend.
    Description: Insert rows with a leading mask and columns in a sliced view.
    Expectation: The writes reach the base tensor and leave unselected entries intact.
    """
    x = msa.zeros((2, 2, 3), device=device, dtype=msa.int64)
    rows = msa.tensor([[True, False], [False, True]], device=device)
    data = msa.tensor([[1, 2, 3], [4, 5, 6]], device=device)
    x[rows] = data
    assert x[rows].tolist() == data.tolist()
    assert x.tolist() == [[[1, 2, 3], [0, 0, 0]], [[0, 0, 0], [4, 5, 6]]]

    columns = msa.tensor([True, False, True], device=device)
    x[:, 1, columns] = msa.tensor([[7, 8], [9, 10]], device=device)
    assert x.tolist() == [[[1, 2, 3], [7, 0, 8]], [[0, 0, 0], [9, 5, 10]]]


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("rows", [1, 2])
def test_masked_scatter_backward(device, rows):
    """
    Feature: Out-of-place masked scatter on Ascend.
    Description: Backpropagate through a broadcast or exact input and a partially used source.
    Expectation: The input is unchanged, broadcast gradients accumulate and unused source gradients are zero.
    """
    x = msa.tensor([[1., 2., 3.]] * rows, device=device, requires_grad=True)
    source = msa.tensor([4., 5., 6., 7.], device=device, requires_grad=True)
    mask = msa.tensor([[True, False, True], [False, True, False]], device=device)
    out = x.masked_scatter(mask, source)
    assert out.tolist() == [[4, 2, 5], [1, 6, 3]]
    assert x.tolist() == [[1, 2, 3]] * rows
    out.square().sum().backward()
    assert x.grad.device == source.grad.device == x.device
    assert x.grad.tolist() == ([[2, 4, 6]] if rows == 1 else [[0, 4, 0], [2, 0, 6]])
    assert source.grad.tolist() == [8, 10, 12, 0]


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_index_arithmetic_and_cpu_factories(device):
    """
    Feature: Mixed CPU and Ascend tensor placement.
    Description: Use scalar index arithmetic on the NPU and create CPU tensors while Ascend is active.
    Expectation: The operations keep their input devices and do not change the current target.
    """
    x = msa.tensor([1, 4, 7], device=device)
    quotient, remainder = x // 3, x % 3
    assert quotient.device == remainder.device == x.device
    assert quotient.tolist() == [0, 1, 2]
    assert remainder.tolist() == [1, 1, 1]
    cpu = x.new_tensor([1, 1, 1], device="cpu")
    filled = cpu.new_full((3,), 1)
    assert cpu.device.type == filled.device.type == "cpu"
    assert msa.equal(cpu, filled) is True
    assert ms.get_current_device().device_target == "Ascend"


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_order_and_bound_indices(device):
    """
    Feature: Index selection on Ascend.
    Description: Sort an index row, compute its running maximum and clamp the original data.
    Expectation: Indices stay on the NPU and in-place bounds preserve the original tensor identity.
    """
    x = msa.tensor([[3, 1, 2, 5]], dtype=msa.int64, device=device)
    sorted_row = x.sort(-1)
    assert sorted_row.values.tolist() == [[1, 2, 3, 5]]
    assert sorted_row.indices.tolist() == [[1, 2, 0, 3]]
    maxima = msa.cummax(x, dim=1)
    assert maxima.values.tolist() == [[3, 3, 3, 5]]
    assert maxima.indices.tolist() == [[0, 0, 0, 3]]
    assert maxima.indices.device == sorted_row.indices.device == x.device
    assert maxima.indices.dtype == sorted_row.indices.dtype == msa.int64
    assert x.clamp_max_(3) is x and x.clamp_min_(2) is x
    assert x.tolist() == [[3, 2, 2, 3]]
    assert x.amax().item() == 3 and msa.amin(x).item() == 2
