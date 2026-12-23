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
"""Public Tensor.clamp_min overloads, promotion and derivatives."""
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=512)
@pytest.mark.parametrize('dtype', [ms.int32, ms.int64, ms.float16, ms.bfloat16, ms.float32, ms.float64])
@pytest.mark.parametrize('minimum', [True, 0, 0.5])
def test_clamp_min_scalar(dtype, minimum):
    """
    Feature: Tensor.clamp_min scalar overload.
    Description: Check required scalar bounds, promotion and input preservation.
    Expectation: Values and dtype follow the scalar promotion contract.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([-2, 0, 2], dtype)
    result = x.clamp_min(min=minimum)
    expected_dtype = ms.float32 if dtype in (ms.int32, ms.int64) and isinstance(minimum, float) else dtype
    assert result.dtype == expected_dtype
    np.testing.assert_array_equal(result.astype(ms.float64).asnumpy(), np.maximum([-2, 0, 2], minimum))
    np.testing.assert_array_equal(x.astype(ms.float64).asnumpy(), [-2, 0, 2])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=512)
def test_clamp_min_tensor_broadcast_and_promotion():
    """
    Feature: Tensor.clamp_min tensor overload.
    Description: Expand both inputs and distinguish zero-dimensional promotion.
    Expectation: Broadcast outputs and zero-dimensional result_type are correct.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([[-2.], [0.], [2.]], ms.float16)
    lower = Tensor([[0., 1.]], ms.float32)
    result = x.clamp_min(lower)
    assert result.dtype == ms.float32
    np.testing.assert_array_equal(result.asnumpy(), [[0., 1.], [0., 1.], [2., 2.]])
    scalar_tensor = Tensor(0.5, ms.float32)
    result = x.clamp_min(scalar_tensor)
    assert result.dtype == ms.float16
    np.testing.assert_array_equal(result.asnumpy(), [[0.5], [0.5], [2.]])
    empty = Tensor(np.empty((0, 1), np.float32)).clamp_min(lower)
    assert empty.shape == (0, 2)
    noncontiguous = Tensor(np.arange(6).reshape(2, 3), ms.float32).transpose(1, 0)
    np.testing.assert_array_equal(noncontiguous.clamp_min(2).asnumpy(), np.maximum(np.arange(6).reshape(2, 3).T, 2))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=512)
def test_clamp_min_backward():
    """
    Feature: Tensor.clamp_min gradients.
    Description: Check ties, broadcast reductions and mixed input gradient dtypes.
    Expectation: Ties belong to input and each gradient restores its input dtype.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([[-2.], [0.], [2.]], ms.float16)
    lower = Tensor([[0., 1.]], ms.float32)
    dx, dmin = ms.grad(lambda a, b: a.clamp_min(b).sum(), (0, 1))(x, lower)
    assert dx.dtype == ms.float16
    assert dmin.dtype == ms.float32
    np.testing.assert_array_equal(dx.asnumpy(), [[0.], [1.], [2.]])
    np.testing.assert_array_equal(dmin.asnumpy(), [[1., 2.]])
    scalar_dx = ms.grad(lambda a: a.clamp_min(0).sum())(x)
    np.testing.assert_array_equal(scalar_dx.asnumpy(), [[0.], [1.], [1.]])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=512)
def test_clamp_min_nan_and_second_derivative():
    """
    Feature: Tensor.clamp_min boundary and higher derivative behavior.
    Description: Check NaN gradient masks and second derivatives through sensitivity.
    Expectation: NaN comparisons produce zero gradients; the active quadratic branch has curvature two.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([np.nan, -1., 0., 1.], ms.float32)
    lower = Tensor(0., ms.float32)
    np.testing.assert_array_equal(x.clamp_min(lower).asnumpy(), [np.nan, 0., 0., 1.])
    dx, dmin = ms.grad(lambda a, b: a.clamp_min(b).sum(), (0, 1))(x, lower)
    np.testing.assert_array_equal(dx.asnumpy(), [0., 0., 1., 1.])
    np.testing.assert_array_equal(dmin.asnumpy(), 1.)
    curvature = ms.grad(ms.grad(lambda a: (a.clamp_min(0.) ** 2).sum()))
    np.testing.assert_array_equal(curvature(Tensor([-1., 0., 1.], ms.float32)).asnumpy(), [0., 2., 2.])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=512)
@pytest.mark.parametrize('args', [(), (None,), ([],)])
def test_clamp_min_invalid_min(args):
    """
    Feature: Tensor.clamp_min required bound.
    Description: Reject omission, None and list values at the public parser.
    Expectation: TypeError is raised without accepting a default lower bound.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([1.], ms.float32)
    with pytest.raises(TypeError):
        x.clamp_min(*args)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=512)
def test_clamp_min_float64_scalar_precision():
    """
    Feature: Tensor.clamp_min floating-point scalar precision.
    Description: Distinguish the original Python lower bound from its float32 rounding.
    Expectation: Forward values and the comparison used by backward retain available double precision.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([1.00000002, 1.00000004], ms.float64)
    minimum = 1.00000003
    np.testing.assert_array_equal(x.clamp_min(minimum).asnumpy(), [minimum, 1.00000004])
    np.testing.assert_array_equal(ms.grad(lambda a: a.clamp_min(minimum).sum())(x).asnumpy(), [0., 1.])
