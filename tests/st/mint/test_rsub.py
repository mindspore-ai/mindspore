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
"""Ascend PyNative rsub public overload and differentiation tests."""
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, mint, ops
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.uint8, ms.int8, ms.int16, ms.int32, ms.int64,
                                   ms.float16, ms.bfloat16, ms.float32, ms.float64,
                                   ms.complex64, ms.complex128])
def test_rsub_order_and_overloads(dtype):
    """
    Feature: mint.rsub scalar and tensor overloads.
    Description: Verify subtraction order, nondefault alpha, dtype and broadcasting.
    Expectation: Each overload computes other - alpha * input with the expected dtype.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([[1], [2]], dtype)
    other = Tensor([5, 7, 9], dtype)
    output = mint.rsub(input=x, other=other, alpha=2)
    assert output.dtype == dtype
    values = output.float().asnumpy() if dtype == ms.bfloat16 else output.asnumpy()
    np.testing.assert_array_equal(values, np.array([[3, 5, 7], [1, 3, 5]]))
    scalar = mint.rsub(x, 5, 2)
    assert scalar.dtype == dtype
    values = scalar.float().asnumpy() if dtype == ms.bfloat16 else scalar.asnumpy()
    np.testing.assert_array_equal(values, np.array([[3], [1]]))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
def test_rsub_promotion():
    """
    Feature: mint.rsub dtype promotion.
    Description: Check floating scalar and mixed tensor promotion before allocation.
    Expectation: Scalar promotes integer to float32; tensor result uses promoted dtype.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([1, 2], ms.int32)
    output = mint.rsub(x, 3.5, alpha=0.5)
    assert output.dtype == ms.float32
    np.testing.assert_array_equal(output.asnumpy(), [3., 2.5])
    output = mint.rsub(x, Tensor([4., 6.], ms.float64), alpha=0.5)
    assert output.dtype == ms.float64
    np.testing.assert_array_equal(output.asnumpy(), [3.5, 5.])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
def test_rsub_broadcast_grad_and_gradgrad():
    """
    Feature: mint.rsub differentiation.
    Description: Check signs, alpha, broadcast reduction and second derivatives.
    Expectation: Both input gradients and the scalar second derivative are correct.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([[1.], [2.]], ms.float32)
    y = Tensor([5., 7., 9.], ms.float32)
    dx, dy = ms.grad(lambda a, b: mint.rsub(a, b, alpha=2).sum(), (0, 1))(x, y)
    np.testing.assert_array_equal(dx.asnumpy(), [[-6.], [-6.]])
    np.testing.assert_array_equal(dy.asnumpy(), [2., 2., 2.])

    def loss(a):
        output = mint.rsub(a, 5., alpha=2)
        return (output * output).sum()

    second = ms.grad(lambda a: ms.grad(loss)(a).sum())(x)
    np.testing.assert_array_equal(second.asnumpy(), [[8.], [8.]])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
def test_rsub_complex_real_gradient():
    """
    Feature: mint.rsub mixed real and complex gradients.
    Description: Return real input gradients and preserve complex other gradients.
    Expectation: Broadcasted sensitivities are reduced and cast to each input dtype.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([[1.], [2.]], ms.float32)
    y = Tensor([5.+1.j, 7.-2.j], ms.complex64)
    sensitivity = Tensor(np.full((2, 2), 1.+2.j), ms.complex64)
    grad = ops.GradOperation(get_all=True, sens_param=True)(lambda a, b: mint.rsub(a, b, alpha=2))
    dx, dy = grad(x, y, sensitivity)
    assert dx.dtype == ms.float32
    assert dy.dtype == ms.complex64
    np.testing.assert_array_equal(dx.asnumpy(), [[-4.], [-4.]])
    np.testing.assert_array_equal(dy.asnumpy(), [2.+4.j, 2.+4.j])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('kwargs', [{'other': None}, {'other': 3, 'alpha': None}])
def test_rsub_reject_none(kwargs):
    """
    Feature: mint.rsub public argument validation.
    Description: None is not a scalar or Tensor and is not a default alpha value.
    Expectation: Invalid arguments raise TypeError through the public generated parser.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    with pytest.raises(TypeError):
        mint.rsub(Tensor([1.], ms.float32), **kwargs)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
def test_rsub_complex_scalar_alpha():
    """
    Feature: mint.rsub complex scalar parameters.
    Description: Check wrapped scalar promotion, complex alpha and its conjugate gradient.
    Expectation: Float64 retains complex128 precision and input gradient conjugates alpha.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    real = Tensor([1., 2.], ms.float64)
    promoted = mint.rsub(real, 3.+2.j)
    assert promoted.dtype == ms.complex128
    np.testing.assert_array_equal(promoted.asnumpy(), [2.+2.j, 1.+2.j])
    x = Tensor([1.+2.j, 2.-1.j], ms.complex128)
    alpha = 1.+1.j
    sensitivity = Tensor([1.+2.j, 1.+2.j], ms.complex128)
    output = mint.rsub(x, 3.+2.j, alpha=alpha)
    np.testing.assert_array_equal(output.asnumpy(), (3.+2.j) - alpha * x.asnumpy())
    grad = ops.GradOperation(sens_param=True)(lambda a: mint.rsub(a, 3.+2.j, alpha=alpha))
    np.testing.assert_array_equal(grad(x, sensitivity).asnumpy(), [-3.-1.j, -3.-1.j])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('device', ['CPU', 'Ascend'])
def test_rsub_complex32_rejection(device):
    """
    Feature: mint.rsub unsupported complex32 output.
    Description: Float16 vector plus complex zero-dimensional tensor needs complex32.
    Expectation: The unsupported output is rejected before allocation, without widening.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([1., 2.], ms.float16)
    other = Tensor(3.+2.j, ms.complex64, device='CPU')
    if device == 'Ascend':
        other = other.move_to('Ascend')
    with pytest.raises(TypeError, match='Complex32'):
        mint.rsub(x, other)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
def test_rsub_alpha_adjacent_one_fp64():
    """
    Feature: mint.rsub exact alpha identity check.
    Description: An adjacent FP64 value above one must still scale a large sensitivity.
    Expectation: Gradient multiplication is retained and the one-unit difference is exact.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    alpha = float(np.nextafter(1., 2.))
    sensitivity = Tensor([2.**52], ms.float64)
    gradient = ops.GradOperation(sens_param=True)(lambda x: mint.rsub(x, 3., alpha=alpha))
    actual = gradient(Tensor([0.], ms.float64), sensitivity)
    np.testing.assert_array_equal(actual.asnumpy(), [-4503599627370497.])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.complex64, ms.complex128])
def test_rsub_complex_second_derivatives(dtype):
    """
    Feature: mint.rsub complex higher derivatives.
    Description: Differentiate a real squared norm through complex scalar alpha.
    Expectation: Both real and imaginary Hessian directions equal 2 * abs(alpha)**2.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([1.+2.j, 2.-1.j], dtype)

    def loss(value):
        output = mint.rsub(value, 3.+2.j, alpha=1.+2.j)
        real = output.real()
        imag = output.imag()
        return (real * real + imag * imag).sum()

    second = ops.GradOperation(sens_param=True)(ms.grad(loss))
    for direction in [1.+0.j, 0.+1.j]:
        actual = second(x, Tensor([direction, direction], dtype))
        np.testing.assert_array_equal(actual.asnumpy(), [10 * direction, 10 * direction])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('device', ['CPU', 'Ascend'])
def test_rsub_zero_dimensional_alpha(device):
    """
    Feature: mint.rsub scalar Tensor alpha conversion.
    Description: Match the public Number contract for complex zero-dimensional CPU/NPU alpha.
    Expectation: Zero-dimensional alpha preserves value; one-dimensional alpha is rejected.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = Tensor([1.+2.j, 2.-1.j], ms.complex128)
    alpha = Tensor(1.+2.j, ms.complex128, device='CPU')
    if device == 'Ascend':
        alpha = alpha.move_to('Ascend')
    output = mint.rsub(x, 3., alpha=alpha)
    np.testing.assert_array_equal(output.asnumpy(), 3. - (1.+2.j) * x.asnumpy())
    with pytest.raises(TypeError):
        mint.rsub(x, 3., alpha=Tensor([1.+2.j], ms.complex128))
        ms.runtime.synchronize()
