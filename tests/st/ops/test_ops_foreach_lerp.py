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
"""Tests for mint._foreach_lerp and mint._foreach_lerp_."""

# pylint: disable=protected-access
# This module intentionally exercises the experimental private mint._foreach_lerp* APIs.

import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint
from tests.mark_utils import arg_mark

_TOL = {ms.float16: (2e-2, 2e-2), ms.bfloat16: (3e-2, 3e-2), ms.float32: (1e-4, 1e-4)}


def _numpy_list(count, shape, seed):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(shape).astype(np.float32) for _ in range(count)]


def _as_tensors(numpy_list, dtype):
    return [Tensor(item, dtype) for item in numpy_list]


def _close(actual, expected, dtype):
    rtol, atol = _TOL[dtype]
    np.testing.assert_allclose(actual.astype(np.float32), expected.astype(np.float32), rtol=rtol, atol=atol)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.bfloat16])
def test_foreach_lerp_scalar(dtype):
    """Feature: mint._foreach_lerp with scalar weight.

    Description: Apply _foreach_lerp to tensor lists with a scalar weight on Ascend PyNative.

    Expectation: Each element matches input + weight * (tensors1 - input).
    """
    input_np = _numpy_list(3, (4, 8), 0)
    other_np = _numpy_list(3, (4, 8), 1)
    input_t = _as_tensors(input_np, dtype)
    other_t = _as_tensors(other_np, dtype)
    weight = 0.3
    out = mint._foreach_lerp(input_t, other_t, weight)
    out = list(out)
    assert len(out) == len(input_np)
    for o, s, e in zip(out, input_np, other_np):
        _close(o.asnumpy(), s + weight * (e - s), dtype)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.bfloat16])
def test_foreach_lerp_list(dtype):
    """Feature: mint._foreach_lerp with tensor-list weight.

    Description: Apply _foreach_lerp to tensor lists with a tensor-list weight on Ascend PyNative.

    Expectation: Each element matches input + weight * (tensors1 - input).
    """
    input_np = _numpy_list(2, (5, 6), 2)
    other_np = _numpy_list(2, (5, 6), 3)
    weight_np = _numpy_list(2, (5, 6), 4)
    out = mint._foreach_lerp(_as_tensors(input_np, dtype), _as_tensors(other_np, dtype),
                             _as_tensors(weight_np, dtype))
    out = list(out)
    assert len(out) == len(input_np)
    for o, s, e, w in zip(out, input_np, other_np, weight_np):
        _close(o.asnumpy(), s + w * (e - s), dtype)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
@pytest.mark.parametrize('dtype', [ms.float32, ms.bfloat16])
def test_foreach_lerp_inplace_scalar(dtype):
    """Feature: mint._foreach_lerp_ with scalar weight.

    Description: Apply the in-place _foreach_lerp_ to tensor lists with a scalar weight.

    Expectation: Returns the original list and updates each self tensor in place.
    """
    input_np = [item.copy() for item in _numpy_list(2, (3, 3), 5)]
    other_np = _numpy_list(2, (3, 3), 6)
    input_t = _as_tensors(input_np, dtype)
    other_t = _as_tensors(other_np, dtype)
    versions = [getattr(item, "_version") for item in input_t]
    weight = 0.25
    result = mint._foreach_lerp_(input_t, other_t, weight)
    ms.runtime.synchronize()
    assert result is input_t
    assert [getattr(item, "_version") for item in input_t] == [version + 1 for version in versions]
    for t, s, e in zip(input_t, input_np, other_np):
        _close(t.asnumpy(), s + weight * (e - s), dtype)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
@pytest.mark.parametrize('dtype', [ms.float32, ms.bfloat16])
def test_foreach_lerp_inplace_list(dtype):
    """Feature: mint._foreach_lerp_ with tensor-list weight.

    Description: Apply the in-place _foreach_lerp_ to tensor lists with a tensor-list weight.

    Expectation: Returns the original list and updates each self tensor in place.
    """
    input_np = [item.copy() for item in _numpy_list(2, (4, 5), 7)]
    other_np = _numpy_list(2, (4, 5), 8)
    weight_np = _numpy_list(2, (4, 5), 9)
    input_t = _as_tensors(input_np, dtype)
    other_t = _as_tensors(other_np, dtype)
    weight_t = _as_tensors(weight_np, dtype)
    versions = [getattr(item, "_version") for item in input_t]
    result = mint._foreach_lerp_(input_t, other_t, weight_t)
    ms.runtime.synchronize()
    assert result is input_t
    assert [getattr(item, "_version") for item in input_t] == [version + 1 for version in versions]
    for t, s, e, w in zip(input_t, input_np, other_np, weight_np):
        _close(t.asnumpy(), s + w * (e - s), dtype)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
@pytest.mark.parametrize('kind', ['scalar', 'list'])
def test_foreach_lerp_inplace_leaf_rejected(kind):
    """Feature: mint._foreach_lerp_ leaf checks.

    Description: Mutate a leaf that requires grad through the scalar or list overload.

    Expectation: The same invalid in-place leaf usage is rejected before backward.
    """
    def function(value):
        other = mint.mul(value, 0.5)
        if kind == 'scalar':
            mint._foreach_lerp_([value], [other], 0.25)
        else:
            mint._foreach_lerp_([value], [other], [mint.mul(value, 0.1)])
        return mint.sum(value)

    with pytest.raises(RuntimeError):
        ms.grad(function)(Tensor([1., 2.], ms.float32))
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
def test_foreach_lerp_inplace_scalar_grad():
    """Feature: mint._foreach_lerp_ reverse mode with scalar weight.

    Description: Differentiate mutated non-leaf tensor lists with a scalar weight.

    Expectation: Gradients match the pre-update lerp coefficients for every input.
    """
    def function(first, second, other):
        values = [mint.mul(first, 2.), mint.mul(second, 3.)]
        ends = [other, mint.add(other, 1.)]
        mint._foreach_lerp_(values, ends, 0.25)
        return mint.sum(values[0]) + mint.sum(values[1])

    first = Tensor([1., 2.], ms.float32)
    second = Tensor([3., 4.], ms.float32)
    other = Tensor([5., 6.], ms.float32)
    d_first, d_second, d_other = ms.grad(function, (0, 1, 2))(first, second, other)
    np.testing.assert_allclose(d_first.asnumpy(), np.full((2,), 1.5, np.float32), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(d_second.asnumpy(), np.full((2,), 2.25, np.float32), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(d_other.asnumpy(), np.full((2,), 0.5, np.float32), rtol=1e-5, atol=1e-5)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
def test_foreach_lerp_inplace_list_grad():
    """Feature: mint._foreach_lerp_ reverse mode with tensor-list weight.

    Description: Differentiate mutated non-leaf tensor lists with per-element tensor weights.

    Expectation: Gradients for inputs and weights match the pre-update lerp formula.
    """
    def function(first, second, other, weight0, weight1):
        values = [mint.mul(first, 2.), mint.mul(second, 3.)]
        ends = [other, mint.add(other, 1.)]
        mint._foreach_lerp_(values, ends, [weight0, weight1])
        return mint.sum(values[0]) + mint.sum(values[1])

    first_np = np.array([1., 2.], np.float32)
    second_np = np.array([3., 4.], np.float32)
    other_np = np.array([5., 6.], np.float32)
    weight0_np = np.array([0.2, 0.3], np.float32)
    weight1_np = np.array([0.4, 0.1], np.float32)
    grads = ms.grad(function, (0, 1, 2, 3, 4))(
        Tensor(first_np, ms.float32), Tensor(second_np, ms.float32), Tensor(other_np, ms.float32),
        Tensor(weight0_np, ms.float32), Tensor(weight1_np, ms.float32))
    d_first, d_second, d_other, d_weight0, d_weight1 = [grad.asnumpy() for grad in grads]
    np.testing.assert_allclose(d_first, 2. * (1. - weight0_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(d_second, 3. * (1. - weight1_np), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(d_other, weight0_np + weight1_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(d_weight0, other_np - 2. * first_np, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(d_weight1, (other_np + 1.) - 3. * second_np, rtol=1e-5, atol=1e-5)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
def test_foreach_lerp_length_mismatch():
    """Feature: length mismatch contract.

    Description: Pass tensor lists with different lengths to mint._foreach_lerp.

    Expectation: Raises ValueError before execution.
    """
    input_t = [Tensor(np.ones((2, 2), np.float32), ms.float32) for _ in range(2)]
    other_t = [Tensor(np.ones((2, 2), np.float32), ms.float32) for _ in range(3)]
    with pytest.raises(ValueError):
        mint._foreach_lerp(input_t, other_t, 0.5)
