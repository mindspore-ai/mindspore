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
"""Regression tests for native MSAdapter routing of unflatten and _foreach_lerp."""

# pylint: disable=protected-access

import os

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa

import torch  # pylint: disable=wrong-import-order

from tests.mark_utils import arg_mark


@pytest.fixture(scope="module", name="ascend_runtime", autouse=True)
def configure_ascend_runtime():
    """Configure one Ascend device for the MSAdapter routing checks."""
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device_id)
    ms.set_context(mode=ms.PYNATIVE_MODE)
    return f"npu:{device_id}"


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
def test_msa_torch_unflatten_routes_native(ascend_runtime):
    """
    Feature: torch.unflatten native routing through MSAdapter.
    Description: Unflatten with negative dim and inferred -1 size through the torch proxy.
    Expectation: Output shape and values match the native unflatten semantics.
    """
    values = np.arange(72, dtype=np.float32).reshape(2, 12, 3)
    inputs = msa.Tensor(values).to(ascend_runtime)
    output = torch.unflatten(input=inputs, dim=-2, sizes=[3, -1])
    ms.runtime.synchronize()
    assert tuple(output.shape) == (2, 3, 4, 3)
    assert output.dtype == ms.float32
    np.testing.assert_array_equal(output.asnumpy(), values.reshape(2, 3, 4, 3))


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
def test_msa_torch_unflatten_backward(ascend_runtime):
    """
    Feature: torch.unflatten automatic differentiation through MSAdapter.
    Description: Differentiate a square loss after unflatten with an inferred dimension.
    Expectation: Input gradient matches the native unflatten view route.
    """
    values = np.arange(24, dtype=np.float32).reshape(2, 12) / 10
    inputs = msa.Tensor(values).to(ascend_runtime).requires_grad_(True)
    output = torch.unflatten(inputs, 1, (3, -1))
    (output * output).sum().backward()
    ms.runtime.synchronize()
    np.testing.assert_allclose(inputs.grad.asnumpy(), 2 * values, rtol=1e-5, atol=1e-6)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
@pytest.mark.parametrize("inplace", [False, True])
def test_msa_torch_foreach_lerp_exports(inplace, ascend_runtime):
    """
    Feature: torch._foreach_lerp/_foreach_lerp_ exports through MSAdapter.
    Description: Call both public torch compatibility exports on Ascend tensor lists.
    Expectation: Out-of-place returns new lists; in-place mutates and returns the input list.
    """
    assert callable(getattr(torch, "_foreach_lerp", None))
    assert callable(getattr(torch, "_foreach_lerp_", None))
    start_np = [np.array([[0.0, 1.0], [2.0, 3.0]], np.float32),
                np.array([[-1.0, 0.5], [1.5, -2.0]], np.float32)]
    end_np = [np.array([[2.0, -1.0], [0.0, 1.0]], np.float32),
              np.array([[0.5, 1.5], [-0.5, 2.0]], np.float32)]
    start = [msa.Tensor(item).to(ascend_runtime) for item in start_np]
    end = [msa.Tensor(item).to(ascend_runtime) for item in end_np]
    if inplace:
        weight = 0.25
        versions = [getattr(item, "_version") for item in start]
        result = torch._foreach_lerp_(start, end, weight)
        ms.runtime.synchronize()
        assert result is start
        assert [getattr(item, "_version") for item in start] == [version + 1 for version in versions]
        actual = start
    else:
        weight = 0.3
        result = torch._foreach_lerp(start, end, weight)
        ms.runtime.synchronize()
        assert isinstance(result, tuple) and len(result) == len(start_np)
        actual = list(result)
    assert len(actual) == len(start_np)
    for output, start_value, end_value in zip(actual, start_np, end_np):
        expected = start_value + weight * (end_value - start_value)
        np.testing.assert_allclose(output.asnumpy(), expected, rtol=1e-5, atol=1e-6)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("mismatch", ["tensors1", "weight"])
def test_msa_torch_foreach_lerp_length_mismatch(inplace, mismatch, ascend_runtime):
    """
    Feature: torch._foreach_lerp/_foreach_lerp_ length mismatch contract through MSAdapter.
    Description: Pass mismatched tensor-list lengths through the torch entry points.
    Expectation: Raises RuntimeError matching PyTorch before running the operator.
    """
    start = [msa.Tensor(np.ones((2, 2), np.float32)).to(ascend_runtime) for _ in range(2)]
    if mismatch == "tensors1":
        end = [msa.Tensor(np.ones((2, 2), np.float32)).to(ascend_runtime)]
        weight = 0.5
    else:
        end = [msa.Tensor(np.ones((2, 2), np.float32)).to(ascend_runtime) for _ in range(2)]
        weight = [msa.Tensor(np.ones((2, 2), np.float32)).to(ascend_runtime)]
    entry = torch._foreach_lerp_ if inplace else torch._foreach_lerp
    with pytest.raises(RuntimeError, match="Tensor lists must have the same number of tensors"):
        entry(start, end, weight)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
def test_msa_torch_foreach_lerp_inplace_leaf_rejected(ascend_runtime):
    """
    Feature: torch._foreach_lerp_ in-place leaf checks through MSAdapter.
    Description: Mutate a leaf tensor that requires grad inside a differentiation function.
    Expectation: The invalid in-place leaf usage is rejected before backward.
    """
    def function(value):
        other = value * 0.5
        torch._foreach_lerp_([value], [other], 0.25)
        return value.sum()

    with pytest.raises(RuntimeError):
        ms.grad(function)(msa.Tensor([1., 2.], ms.float32).to(ascend_runtime))
        ms.runtime.synchronize()


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=1.0)
def test_msa_torch_foreach_lerp_inplace_backward(ascend_runtime):
    """
    Feature: torch._foreach_lerp_ reverse mode through MSAdapter.
    Description: Differentiate mutated non-leaf tensor lists created from leaf inputs.
    Expectation: Input gradients match the pre-update lerp coefficients.
    """
    first = msa.Tensor(np.array([1., 2.], np.float32)).to(ascend_runtime).requires_grad_(True)
    second = msa.Tensor(np.array([3., 4.], np.float32)).to(ascend_runtime).requires_grad_(True)
    other = msa.Tensor(np.array([5., 6.], np.float32)).to(ascend_runtime).requires_grad_(True)
    values = [first * 2.0, second * 3.0]
    ends = [other, other + 1.0]
    torch._foreach_lerp_(values, ends, 0.25)
    (values[0].sum() + values[1].sum()).backward()
    ms.runtime.synchronize()
    np.testing.assert_allclose(first.grad.asnumpy(), np.full((2,), 1.5, np.float32), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(second.grad.asnumpy(), np.full((2,), 2.25, np.float32), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(other.grad.asnumpy(), np.full((2,), 0.5, np.float32), rtol=1e-5, atol=1e-5)
