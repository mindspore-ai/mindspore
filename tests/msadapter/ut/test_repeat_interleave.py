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
"""Contract tests for PyTorch-compatible ``repeat_interleave``."""

# Import order intentionally installs the MSAdapter Torch proxy first.
# pylint: disable=wrong-import-order,protected-access

import pytest

import mindspore as ms
from mindspore import msadapter as msa
from msadapter.ops import other as msa_other
import torch


@pytest.fixture(autouse=True)
def _cpu_device_context():
    with ms.DeviceCtx("CPU", 0):
        yield


def test_repeat_interleave_exports_and_positional_keyword_forms():
    """
    Feature: repeat_interleave function/method argument binding.
    Description: Exercise positional and keyword input/repeats/dim forms.
    Expectation: Mirrors PyTorch values, shapes and preserves input dtype.
    """
    assert torch.repeat_interleave is msa.repeat_interleave
    tensor = msa.tensor([[1, 2], [3, 4]])
    expected = [[1, 2], [1, 2], [3, 4], [3, 4]]
    assert torch.repeat_interleave(tensor, 2, 0).tolist() == expected
    assert torch.repeat_interleave(tensor, 2, dim=0).tolist() == expected
    assert tensor.repeat_interleave(2, dim=0).tolist() == expected
    assert tensor.repeat_interleave(repeats=2, dim=0).tolist() == expected
    assert torch.repeat_interleave(input=tensor, repeats=2, dim=0).tolist() == expected
    assert torch.repeat_interleave(tensor, 2, -1).tolist() == [[1, 1, 2, 2], [3, 3, 4, 4]]
    assert torch.repeat_interleave(tensor, 2).tolist() == [1, 1, 2, 2, 3, 3, 4, 4]
    assert torch.repeat_interleave(tensor, 0, dim=0).shape == (0, 2)
    empty = msa.empty(0, dtype=msa.int64)
    assert torch.repeat_interleave(empty, 3, dim=0).shape == (0,)
    assert torch.repeat_interleave(msa.tensor(5), 2).tolist() == [5, 5]


def test_repeat_interleave_tensor_repeats_and_bool():
    """
    Feature: repeats as 0-D/1-D Tensor and bool input.
    Description: Check tensor repeats, length validation and bool preservation.
    Expectation: Values/shape match PyTorch and invalid repeats raise typed errors.
    """
    tensor = msa.tensor([[1, 2], [3, 4]])
    tensor_repeats = msa.tensor([1, 2])
    assert torch.repeat_interleave(tensor, tensor_repeats, dim=0).tolist() == [
        [1, 2], [3, 4], [3, 4]]
    assert torch.repeat_interleave(tensor, msa.tensor(2), dim=0).tolist() == [
        [1, 2], [1, 2], [3, 4], [3, 4]]
    bool_input = msa.tensor([True, False])
    result = torch.repeat_interleave(bool_input, 2)
    assert result.dtype == msa.bool_
    assert result.tolist() == [True, True, False, False]
    with pytest.raises(RuntimeError, match="repeats must have the same size"):
        torch.repeat_interleave(tensor, msa.tensor([1, 2, 3]), dim=0)
    with pytest.raises(RuntimeError, match="Repeats must be non-negative"):
        torch.repeat_interleave(tensor, -1, dim=0)
    with pytest.raises(RuntimeError, match="repeats can not be negative"):
        torch.repeat_interleave(tensor, msa.tensor([-1, 1]), dim=0)
    with pytest.raises(NotImplementedError):
        torch.repeat_interleave(tensor, msa.tensor([True, False]), dim=0)
    with pytest.raises(TypeError):
        torch.repeat_interleave(tensor, [1, 2], dim=0)
    with pytest.raises(TypeError):
        torch.repeat_interleave(tensor, 1.5, dim=0)


def test_repeat_interleave_dims_output_size_and_errors():
    """
    Feature: dim range, output_size and argument validation.
    Description: Validate scalar dim, keyword-only output_size and error messages.
    Expectation: Raises PyTorch-compatible errors before backend execution.
    """
    tensor = msa.tensor([[1, 2], [3, 4]])
    assert torch.repeat_interleave(tensor, 2, dim=0, output_size=4).shape == (4, 2)
    with pytest.raises(RuntimeError, match="Invalid output_size, expected 4 but got 3"):
        torch.repeat_interleave(tensor, 2, dim=0, output_size=3)
    with pytest.raises(TypeError):
        torch.repeat_interleave(tensor, 2, 0, 4)
    with pytest.raises(TypeError):
        torch.repeat_interleave(tensor, 2, dim=0, output_size=4.0)
    with pytest.raises(IndexError, match="Dimension out of range"):
        torch.repeat_interleave(tensor, 2, dim=2)
    with pytest.raises(IndexError, match="Dimension out of range"):
        torch.repeat_interleave(msa.tensor(5), 2, dim=0)
    with pytest.raises(TypeError):
        torch.repeat_interleave(tensor, repeats=2, dim=True)


def test_repeat_interleave_fallback_path(monkeypatch):
    """
    Feature: Builds without mint.repeat_interleave use the index-select fallback.
    Description: Force the fallback path for scalar/tensor repeats, bool and empty inputs.
    Expectation: Results match the mint path and PyTorch semantics.
    """
    monkeypatch.setattr(msa_other, "has_repeat_interleave", False)
    tensor = msa.tensor([[1, 2], [3, 4]])
    assert torch.repeat_interleave(tensor, 2, dim=0).tolist() == [
        [1, 2], [1, 2], [3, 4], [3, 4]]
    assert torch.repeat_interleave(tensor, msa.tensor([1, 2]), dim=0).tolist() == [
        [1, 2], [3, 4], [3, 4]]
    bool_result = torch.repeat_interleave(msa.tensor([True, False]), 2)
    assert bool_result.dtype == msa.bool_
    assert bool_result.tolist() == [True, True, False, False]
    assert torch.repeat_interleave(msa.empty(0, dtype=msa.int64), 3, dim=0).shape == (0,)
    assert torch.repeat_interleave(tensor, 2, dim=0, output_size=4).shape == (4, 2)


def test_repeat_interleave_gradient():
    """
    Feature: repeat_interleave autograd.
    Description: Backward through repeated elements.
    Expectation: Input gradient matches repeat counts.
    """
    with msa.enable_grad():
        tensor = msa.tensor([1.0, 2.0], requires_grad=True)
        output = torch.repeat_interleave(tensor, msa.tensor([2, 3]), dim=0)
        output.sum().backward()
        assert tensor.grad.tolist() == [2.0, 3.0]
