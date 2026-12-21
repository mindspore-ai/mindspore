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
    weight = 0.25
    result = mint._foreach_lerp_(input_t, other_t, weight)
    assert result is input_t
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
    result = mint._foreach_lerp_(input_t, other_t, weight_t)
    assert result is input_t
    for t, s, e, w in zip(input_t, input_np, other_np, weight_np):
        _close(t.asnumpy(), s + w * (e - s), dtype)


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
