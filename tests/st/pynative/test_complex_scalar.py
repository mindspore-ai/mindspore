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


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.complex64, ms.complex128])
@pytest.mark.parametrize('subtract', [False, True])
@pytest.mark.parametrize('inplace', [False, True])
def test_complex_alpha_gradient(dtype, subtract, inplace):
    """
    Feature: Complex alpha in add and sub.
    Description: Differentiate both inputs with a non-real sensitivity and a broadcast second input.
    Expectation: The second gradient uses conjugate(alpha) before reducing broadcast dimensions.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    def forward(x, y):
        if inplace:
            result = x.clone()
            return result.sub_(y, alpha=1.+2.j) if subtract else result.add_(y, alpha=1.+2.j)
        return mint.sub(x, y, alpha=1.+2.j) if subtract else mint.add(x, y, alpha=1.+2.j)

    x = Tensor([1.+2.j, 2.-1.j], dtype)
    y = Tensor([3.-1.j], dtype)
    sensitivity = Tensor([1.+3.j, 2.-1.j], dtype)
    dx, dy = ops.GradOperation(get_all=True, sens_param=True)(forward)(x, y, sensitivity)
    assert dx.dtype == dy.dtype == dtype
    np.testing.assert_array_equal(dx.asnumpy(), sensitivity.asnumpy())
    np.testing.assert_array_equal(dy.asnumpy(), [-7.+4.j] if subtract else [7.-4.j])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.complex64, ms.complex128])
def test_complex_inplace_mul_gradient(dtype):
    """
    Feature: In-place multiplication by a complex scalar.
    Description: Multiply a non-leaf tensor and backpropagate a complex sensitivity.
    Expectation: The input gradient uses the conjugated multiplier.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([1.+2.j, 2.-1.j], dtype)
    sensitivity = Tensor([1.+3.j, 2.-1.j], dtype)
    dx = ops.GradOperation(sens_param=True)(lambda value: value.clone().mul_(1.+2.j))(x, sensitivity)
    assert dx.dtype == dtype
    np.testing.assert_array_equal(dx.asnumpy(), [7.+1.j, 0.-5.j])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype,result_dtype', [(ms.int32, ms.complex64), (ms.float32, ms.complex64),
                                               (ms.bfloat16, ms.complex64), (ms.float64, ms.complex128)])
@pytest.mark.parametrize('subtract', [False, True])
def test_complex_scalar_add_sub(dtype, result_dtype, subtract):
    """
    Feature: Mixed real Tensor and complex scalar arithmetic.
    Description: Add or subtract a Python complex number and differentiate floating inputs.
    Expectation: The result retains the imaginary part and gradients match the real input dtype.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    def forward(value):
        return mint.sub(value, 1.+2.j) if subtract else mint.add(value, 1.+2.j)

    x = Tensor([1, 2], dtype)
    output = forward(x)
    assert output.dtype == result_dtype
    np.testing.assert_array_equal(output.asnumpy(), [0.-2.j, 1.-2.j] if subtract else [2.+2.j, 3.+2.j])
    if dtype != ms.int32:
        sensitivity = Tensor([1.+3.j, 2.-1.j], result_dtype)
        dx = ops.GradOperation(sens_param=True)(forward)(x, sensitivity)
        assert dx.dtype == dtype
        np.testing.assert_array_equal(dx.float().asnumpy(), [1., 2.])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('func', [mint.add, mint.sub, mint.mul])
def test_complex_scalar_unsupported_half(func):
    """
    Feature: Unsupported complex32 promotion.
    Description: Combine a float16 tensor with a complex scalar.
    Expectation: Raise TypeError instead of silently discarding the imaginary part.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    with pytest.raises(TypeError, match='[Cc]omplex32'):
        func(Tensor([1.], ms.float16), 1.+2.j)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('func', [mint.add, mint.sub])
@pytest.mark.parametrize('tensor_other', [False, True])
def test_complex_alpha_real_result(func, tensor_other):
    """
    Feature: Complex alpha validation.
    Description: Supply a complex alpha when both operands are real.
    Expectation: Reject the call because alpha cannot promote a real result to complex.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([1.], ms.float32)
    with pytest.raises(TypeError, match='complex alpha'):
        func(x, x if tensor_other else 2., alpha=1.+2.j)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('tensor_other', [False, True])
def test_complex_inplace_sub_float_alpha(tensor_other):
    """
    Feature: In-place subtraction with a floating alpha and complex operands.
    Description: Subtract a scaled complex scalar or tensor from a non-leaf complex tensor.
    Expectation: Preserve the complex result and the gradient of the first operand.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    other = Tensor([1.+2.j], ms.complex64) if tensor_other else 1.+2.j

    def forward(value):
        return value.clone().sub_(other, alpha=0.5)

    x = Tensor([2.+3.j], ms.complex64)
    result = forward(x)
    assert result.dtype == x.dtype
    np.testing.assert_array_equal(result.asnumpy(), [1.5+2.j])
    sensitivity = Tensor([1.+3.j], ms.complex64)
    dx = ops.GradOperation(sens_param=True)(forward)(x, sensitivity)
    assert dx.dtype == x.dtype
    np.testing.assert_array_equal(dx.asnumpy(), sensitivity.asnumpy())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
def test_complex_alpha_promoted_result():
    """
    Feature: Complex alpha validation after type promotion.
    Description: Combine a real tensor and a complex scalar with a non-real alpha.
    Expectation: Both operations use the promoted complex dtype and preserve both components.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([1.], ms.float32)
    added = mint.add(x, 1.+2.j, alpha=2.-1.j)
    subtracted = mint.sub(x, 1.+2.j, alpha=2.-1.j)
    assert added.dtype == subtracted.dtype == ms.complex64
    np.testing.assert_array_equal(added.asnumpy(), [5.+3.j])
    np.testing.assert_array_equal(subtracted.asnumpy(), [-3.-3.j])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
def test_bool_and_complex_scalar_arithmetic():
    """
    Feature: Boolean operands in complex arithmetic.
    Description: Add a complex scalar to a boolean tensor and check subtraction in both orders.
    Expectation: Addition promotes to complex64, while subtraction rejects a boolean operand.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([True], ms.bool_)
    added = mint.add(x, 1.+2.j)
    assert added.dtype == ms.complex64
    np.testing.assert_array_equal(added.asnumpy(), [2.+2.j])
    for value, other in [(x, 1.+2.j), (added, True)]:
        with pytest.raises(TypeError, match='boolean operand'):
            mint.sub(value, other)
            ms.runtime.synchronize()
