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
"""Contract tests for PyTorch-compatible clamp_max/clamp_min APIs."""

# Import order intentionally installs the MSAdapter Torch proxy first.
# pylint: disable=wrong-import-order,protected-access

import pytest

import mindspore as ms
from mindspore import msadapter as msa
import torch


def test_clamp_exports_and_signatures():
    """
    Feature: clamp_max/clamp_min API exports and argument binding.
    Description: Check Torch functional, Tensor method and in-place forms.
    Expectation: All PyTorch names exist and reject invalid/missing arguments.
    """
    for name in ("clamp_max", "clamp_max_", "clamp_min", "clamp_min_"):
        assert getattr(torch, name) is getattr(msa, name)
    for name in ("clamp_max", "clamp_max_", "clamp_min", "clamp_min_"):
        assert hasattr(msa.Tensor, name)
    tensor = msa.tensor([1.0, 2.0, 3.0])
    assert tensor.clamp_max(max=2.0).tolist() == [1.0, 2.0, 2.0]
    assert tensor.clamp_min(min=2.0).tolist() == [2.0, 2.0, 3.0]
    with pytest.raises(TypeError):
        torch.clamp_max(tensor, None)
    with pytest.raises(TypeError):
        torch.clamp_max(tensor)
    with pytest.raises(TypeError):
        torch.clamp_max(tensor, 2.0, 3.0)
    with pytest.raises(TypeError):
        torch.clamp_max(tensor, 2.0, tensor)
    with pytest.raises(TypeError):
        tensor.clamp_max(2.0, 3.0)


def test_clamp_values_broadcast_and_special_values():
    """
    Feature: clamp_max/clamp_min values, broadcasting, NaN, scalars and empty input.
    Description: Cover tensor bounds, broadcasting, 0-D and empty tensors.
    Expectation: Results match PyTorch broadcast and NaN propagation semantics.
    """
    tensor = msa.tensor([[1.0], [5.0]])
    bound = msa.tensor([2.0, 3.0, 4.0])
    result = torch.clamp_max(tensor, bound)
    assert result.shape == (2, 3)
    assert result.tolist() == [[1.0, 1.0, 1.0], [2.0, 3.0, 4.0]]
    min_result = torch.clamp_min(tensor, bound)
    assert min_result.tolist() == [[2.0, 3.0, 4.0], [5.0, 5.0, 5.0]]
    assert torch.clamp_max(msa.tensor(5.0), 2).item() == 2.0
    assert torch.clamp_max(msa.tensor([1.0, float("nan")]), 2.0).tolist()[1] != torch.clamp_max(
        msa.tensor([1.0, float("nan")]), 2.0).tolist()[1]
    nan_bound = msa.tensor([float("nan"), 3.0])
    nan_result = torch.clamp_max(msa.tensor([1.0, 5.0]), nan_bound)
    assert nan_result.tolist()[0] != nan_result.tolist()[0]
    assert nan_result.tolist()[1] == 3.0
    assert torch.clamp_max(msa.tensor([], dtype=ms.float32), 2.0).shape == (0,)
    assert torch.clamp_min(msa.tensor([], dtype=ms.float32), 2.0).shape == (0,)


def test_clamp_dtype_promotion_and_bool():
    """
    Feature: clamp dtype promotion and in-place cast checks.
    Description: Clamp integer/float/bfloat16 tensors with scalar/tensor bounds.
    Expectation: Non-inplace follows PyTorch promotion; in-place rejects cast changes.
    """
    integer = msa.tensor([1, 5], dtype=ms.int64)
    promoted = torch.clamp_max(integer, 2.5)
    assert promoted.dtype == msa.float32
    assert promoted.tolist() == [1.0, 2.5]
    assert torch.clamp_max(integer, 2).dtype == msa.int64
    bf16 = msa.tensor([1.0, 5.0], dtype=ms.bfloat16)
    assert torch.clamp_max(bf16, 2.0).dtype == ms.bfloat16
    assert torch.clamp_max(bf16, 2.0).float().tolist() == [1.0, 2.0]
    assert torch.clamp_min(msa.tensor([1.0, 5.0], dtype=ms.float64), 2.0).dtype == ms.float64
    with pytest.raises(RuntimeError, match="result type"):
        integer.clamp_max_(2.5)
    with pytest.raises(RuntimeError, match="result type"):
        torch.clamp_min_(msa.tensor([1, 5], dtype=ms.int64), 2.5)


def test_clamp_out_semantics():
    """
    Feature: clamp_max/clamp_min out argument.
    Description: Write into provided output and validate autograd/dtype rules.
    Expectation: Output is filled, out= is keyword-only, and grad-mode out is rejected.
    """
    input_tensor = msa.tensor([1.0, 5.0, 2.0])
    out = msa.empty(3)
    returned = torch.clamp_max(input_tensor, 2.0, out=out)
    assert returned is out
    assert out.tolist() == [1.0, 2.0, 2.0]
    out_min = msa.empty(3)
    torch.clamp_min(input_tensor, 2.0, out=out_min)
    assert out_min.tolist() == [2.0, 5.0, 2.0]
    with ms.DeviceCtx("CPU", 0), msa.enable_grad():
        grad_input = msa.tensor([1.0, 5.0], requires_grad=True)
        with pytest.raises(RuntimeError, match="don't support automatic differentiation"):
            torch.clamp_max(grad_input, 2.0, out=msa.empty(2))
        out_grad = msa.tensor([0.0, 0.0], requires_grad=True)
        with pytest.raises(RuntimeError, match="don't support automatic differentiation"):
            torch.clamp_max(msa.tensor([1.0, 5.0]), 2.0, out=out_grad)


def test_clamp_autograd_and_inplace_identity():
    """
    Feature: clamp gradients and in-place identity/version/leaf rules.
    Description: Run autograd, in-place identity, version bump and leaf rejection.
    Expectation: Gradients match PyTorch, in-place preserves object identity and bumps version.
    """
    with ms.DeviceCtx("CPU", 0), msa.enable_grad():
        x = msa.tensor([1.0, 2.0, 3.0], requires_grad=True)
        y = x.clamp_max(2.0)
        y.sum().backward()
        assert x.grad.tolist() == [1.0, 1.0, 0.0]
        x_min = msa.tensor([1.0, 2.0, 3.0], requires_grad=True)
        x_min.clamp_min(2.0).sum().backward()
        assert x_min.grad.tolist() == [0.0, 1.0, 1.0]
        leaf = msa.tensor([1.0, 3.0], requires_grad=True)
        with pytest.raises(RuntimeError, match="leaf Variable"):
            leaf.clamp_max_(2.0)
        with pytest.raises(RuntimeError, match="leaf Variable"):
            leaf.clamp_min_(2.0)
        base = msa.tensor([1.0, 3.0], requires_grad=True)
        view = base.narrow(0, 0, 2)
        with pytest.raises(RuntimeError, match="view of a leaf"):
            view.clamp_max_(2.0)

    value = msa.tensor([1.0, 3.0])
    initial_version = value._version
    result = value.clamp_max_(2.0)
    assert result is value
    assert value.tolist() == [1.0, 2.0]
    assert value._version == initial_version + 1
    result_min = value.clamp_min_(2.0)
    assert result_min is value
    assert value.tolist() == [2.0, 2.0]
    assert value._version == initial_version + 2
    top_level = msa.tensor([1, 3], dtype=ms.int64)
    assert torch.clamp_max_(top_level, 2) is top_level
    assert top_level.tolist() == [1, 2]
    with pytest.raises(RuntimeError, match="must match the size of tensor"):
        msa.tensor([1.0, 3.0]).clamp_max_(msa.tensor([2.0, 2.0, 2.0]))
    with pytest.raises(RuntimeError, match="must match the size of tensor"):
        torch.clamp_max(msa.tensor([1.0, 3.0]), msa.tensor([2.0, 2.0, 2.0]))
