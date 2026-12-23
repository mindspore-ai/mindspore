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
"""Complex Number conversion and ACLNN scalar cache regression."""
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, mint, ops
from mindspore.ops.auto_generate import muls
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.complex64, ms.complex128])
def test_complex_number_and_aclnn_cache(dtype):
    """
    Feature: PyNative complex Number arguments.
    Description: Exercise public and primitive parsers, ACLNN scalars and repeated cache keys.
    Expectation: Real and imaginary scalar components preserve values across calls.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([1.+2.j, -3.+4.j], dtype)
    y = Tensor([2.-1.j, 3.+5.j], dtype)
    scalars = [1.+2.j, 1.-2.j, 2.+1.j, 1.+2.j, complex(0.12345678901234568, -0.9876543210987654)]
    tol = 1.e-6 if dtype == ms.complex64 else 1.e-14
    for scalar in scalars:
        for output in [mint.mul(x, scalar), muls(x, scalar)]:
            assert output.dtype == dtype
            np.testing.assert_allclose(output.asnumpy(), x.asnumpy() * scalar, rtol=tol, atol=tol)
        output = mint.add(x, y, alpha=scalar)
        assert output.dtype == dtype
        np.testing.assert_allclose(output.asnumpy(), x.asnumpy() + scalar * y.asnumpy(), rtol=tol, atol=tol)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('scalar', [True, 2, 0.5])
def test_existing_real_number_arguments(scalar):
    """
    Feature: Existing Number arguments.
    Description: Preserve bool, integer and floating argument parsing after adding complex.
    Expectation: Existing real arguments retain their arithmetic and dtype behavior.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([1., 2.], ms.float32)
    output = mint.mul(x, scalar)
    assert output.dtype == ms.float32
    np.testing.assert_array_equal(output.asnumpy(), x.asnumpy() * scalar)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype,result_dtype', [(ms.int32, ms.complex64), (ms.float32, ms.complex64),
                                               (ms.bfloat16, ms.complex64), (ms.float64, ms.complex128)])
def test_wrapped_complex_scalar_promotion(dtype, result_dtype):
    """
    Feature: Wrapped Python complex scalar promotion.
    Description: Preserve default complex width and the double input precision.
    Expectation: Integral/float32/bfloat16 produce complex64 and float64 produces complex128.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([1, 2], dtype)
    output = mint.mul(x, 1.+2.j)
    assert output.dtype == result_dtype
    np.testing.assert_array_equal(output.asnumpy(), [1.+2.j, 2.+4.j])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
def test_complex_not_real_sequence():
    """
    Feature: Real sequence Number conversion boundary.
    Description: Complex numbers cannot be implicitly narrowed to real interpolation scales.
    Expectation: Invalid complex tuple/list scales raise TypeError with no pending Python error.
    """
    from mindspore.ops.auto_generate import UpsampleNearest1D
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([[[1., 2.]]], ms.float32)
    for scales in [(2.+1.j,), [2.+1.j]]:
        with pytest.raises(TypeError):
            UpsampleNearest1D()(x, None, scales)
            ms.runtime.synchronize()
    output = UpsampleNearest1D()(x, None, (2.,))
    np.testing.assert_array_equal(output.asnumpy(), [[[1., 1., 2., 2.]]])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.float32, ms.float64, ms.complex64, ms.complex128])
def test_complex_scalar_mul_gradient(dtype):
    """
    Feature: Muls complex scalar reverse differentiation.
    Description: Conjugate the scalar and project a complex sensitivity to real input gradients.
    Expectation: Gradients match conjugate(alpha) * sensitivity with each input dtype.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([1., 2.], dtype)
    output = mint.mul(x, 1.+2.j)
    sensitivity = Tensor([1.+3.j, 2.-1.j], output.dtype)
    gradient = ops.GradOperation(sens_param=True)(lambda value: mint.mul(value, 1.+2.j))(x, sensitivity)
    expected = np.array([7.+1.j, 0.-5.j])
    if dtype in [ms.float32, ms.float64]:
        expected = expected.real
    assert gradient.dtype == dtype
    np.testing.assert_array_equal(gradient.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('scalar_dtype', [ms.complex64, ms.complex128])
@pytest.mark.parametrize('device', ['CPU', 'Ascend'])
def test_complex_zero_dimensional_scalar_parameter(scalar_dtype, device):
    """
    Feature: Complex zero-dimensional Number conversion.
    Description: Preserve CPU/NPU scalar Tensor alpha and reject non-scalar Tensor alpha.
    Expectation: Complex scalar Tensor alpha computes the same value as a Python number.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([1.+2.j, 2.-1.j], ms.complex128)
    y = Tensor([3.-1.j, 5.+2.j], ms.complex128)
    scalar = Tensor(1.+2.j, scalar_dtype, device='CPU')
    if device == 'Ascend':
        scalar = scalar.move_to('Ascend')
    actual = mint.add(x, y, alpha=scalar)
    np.testing.assert_array_equal(actual.asnumpy(), x.asnumpy() + (1.+2.j) * y.asnumpy())
    with pytest.raises(TypeError):
        mint.add(x, y, alpha=Tensor([1.+2.j], scalar_dtype))
        ms.runtime.synchronize()
