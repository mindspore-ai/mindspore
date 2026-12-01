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
"""Ascend PyNative tests for mint._foreach_norm."""
import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint
from mindspore.mint import _foreach_norm
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.bfloat16])
@pytest.mark.parametrize('order', [0, 1, 2, 3, 1.5, -1, float('inf'), float('-inf')])
def test_foreach_norm_orders(dtype, order):
    """
    Feature: mint._foreach_norm.
    Description: Fused and fallback orders with all supported floating dtypes.
    Expectation: Scalar outputs match the vector norm of each input.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = [np.array([3., -4.]), np.array([[2., -1.], [3., 6.]])]
    output = _foreach_norm([Tensor(value, dtype) for value in values], order)
    assert isinstance(output, tuple)
    assert len(output) == len(values)
    for result, value in zip(output, values):
        assert result.shape == ()
        assert result.dtype == dtype
        np.testing.assert_allclose(result.float().asnumpy(), np.linalg.norm(value.ravel(), ord=order),
                                   rtol=8e-3, atol=1e-3)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('count', [1, 24, 25, 48, 49])
@pytest.mark.parametrize('order', [1, 2, float('inf')])
def test_foreach_norm_chunk_boundary(count, order):
    """
    Feature: mint._foreach_norm.
    Description: List splitting at the PTA limit of 24 tensors.
    Expectation: All outputs retain their input order across chunks.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    inputs = tuple(Tensor([3. * (i + 1), 4. * (i + 1)], ms.float32) for i in range(count))
    output = _foreach_norm(self=inputs, ord=order)
    factor = {1: 7., 2: 5., float('inf'): 4.}[order]
    np.testing.assert_allclose([item.asnumpy().item() for item in output],
                               factor * np.arange(1, count + 1), rtol=1e-5)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('order', [2, 3])
def test_foreach_norm_promoted_dtype(order):
    """
    Feature: mint._foreach_norm.
    Description: Positional dtype argument in both fused and fallback routes.
    Expectation: Computation returns a float32 scalar without changing the input.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    value = Tensor([3., -4.], ms.float16)
    output = _foreach_norm((value,), order, ms.float32)
    assert output[0].dtype == ms.float32
    assert value.dtype == ms.float16
    np.testing.assert_allclose(output[0].asnumpy(), np.linalg.norm([3., -4.], ord=order), rtol=1e-5)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
def test_foreach_norm_mixed_dtype_and_empty_tensor():
    """
    Feature: mint._foreach_norm.
    Description: Mixed dtypes, empty tensors and zero-dimensional tensors.
    Expectation: Each output has its own input dtype and the correct scalar norm.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = (Tensor([3., 4.], ms.float16), Tensor(np.empty((0, 3)), ms.float32), Tensor(-2., ms.float32))
    output = _foreach_norm(values)
    for result, value, expected in zip(output, values, [5., 0., 2.]):
        assert result.dtype == value.dtype
        assert result.shape == ()
        np.testing.assert_allclose(result.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
def test_foreach_norm_strided_inputs():
    """
    Feature: mint._foreach_norm.
    Description: Dense transposes and strided slices select the corresponding PTA routes.
    Expectation: Norms match the logical input values.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.arange(1, 13, dtype=np.float32).reshape(3, 4)
    source = Tensor(values)
    inputs = (source.transpose(1, 0), source[:, ::2])
    output = _foreach_norm(inputs)
    for result, value in zip(output, (values.T, values[:, ::2])):
        np.testing.assert_allclose(result.asnumpy(), np.linalg.norm(value.ravel()), rtol=1e-5)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('order', [0, 1, 2, 3, 1.5, -1, float('inf'), float('-inf')])
def test_foreach_norm_grad(order):
    """
    Feature: mint._foreach_norm.
    Description: Per-element first derivatives for every norm route.
    Expectation: Input gradients match the analytical derivative.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.array([2., -3., 4.], dtype=np.float32)
    gradient = ms.grad(lambda value: _foreach_norm((value,), order)[0])(Tensor(values))
    if order == 0:
        expected = np.zeros_like(values)
    elif np.isinf(order):
        target = np.max(np.abs(values)) if order > 0 else np.min(np.abs(values))
        mask = np.abs(values) == target
        expected = np.sign(values) * mask / np.sum(mask)
    else:
        norm = np.linalg.norm(values, ord=order)
        expected = np.sign(values) * np.abs(values) ** (order - 1) * norm ** (1 - order)
    np.testing.assert_allclose(gradient.asnumpy(), expected, rtol=1e-4, atol=1e-5)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('order', [1, 2, 3, 1.5, -1, float('inf'), float('-inf')])
def test_foreach_norm_second_grad_and_promoted_grad(order):
    """
    Feature: mint._foreach_norm.
    Description: Second derivative and gradient restoration after dtype promotion.
    Expectation: The norm Hessian product and float16 gradient dtype are correct.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.array([3., 4.], dtype=np.float32)
    first_grad = ms.grad(lambda value: _foreach_norm((value,), order)[0])
    second_grad = ms.grad(lambda value: mint.sum(first_grad(value)))(Tensor(values))
    if np.isinf(order):
        expected = np.zeros_like(values)
    else:
        norm = np.linalg.norm(values, ord=order)
        power = np.sign(values) * np.abs(values) ** (order - 1)
        expected = ((order - 1) * np.abs(values) ** (order - 2) * norm ** (1 - order)
                    + (1 - order) * power * norm ** (1 - 2 * order) * np.sum(power))
    np.testing.assert_allclose(second_grad.asnumpy(), expected, rtol=1e-4, atol=1e-5)
    promoted = ms.grad(lambda value: _foreach_norm((value,), dtype=ms.float32)[0])(
        Tensor(values, ms.float16))
    assert promoted.dtype == ms.float16
    np.testing.assert_allclose(promoted.asnumpy(), values / 5., rtol=1e-3)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('case', ['empty', 'integer', 'narrowing', 'bool_order'])
def test_foreach_norm_invalid_input(case):
    """
    Feature: mint._foreach_norm.
    Description: Invalid input cases rejected by the fixed PTA on Ascend.
    Expectation: Raises RuntimeError including asynchronous execution.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    inputs = [] if case == 'empty' else [Tensor([3, 4], ms.int32 if case == 'integer' else ms.float32)]
    order = True if case == 'bool_order' else 2
    dtype = ms.float16 if case == 'narrowing' else None
    with pytest.raises(RuntimeError):
        _foreach_norm(inputs, order, dtype)
        ms.runtime.synchronize()
