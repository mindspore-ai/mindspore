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
"""Complex Mul/Div gradients with non-real sensitivity and partial gradient inputs."""
import numpy as np
import pytest
import mindspore as ms
from tests.mark_utils import arg_mark


def _gradients(op, x, y, sens, wrt):
    if wrt == 'both':
        return ms.ops.GradOperation(get_all=True, sens_param=True)(op)(x, y, sens)
    if wrt == 'input':
        return (ms.ops.GradOperation(sens_param=True)(lambda a: op(a, y))(x, sens),)
    return (ms.ops.GradOperation(sens_param=True)(lambda b: op(x, b))(y, sens),)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.complex64, ms.complex128])
@pytest.mark.parametrize('name', ['mul', 'div'])
@pytest.mark.parametrize('wrt', ['input', 'other', 'both'])
def test_complex_mul_div_sensitivity(dtype, name, wrt):
    """
    Feature: Complex Mul and Div gradients.
    Description: Broadcast inputs and preserve non-real sensitivity for partial gradients.
    Expectation: Each gradient equals the analytical conjugate derivative.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    a = np.array([[1 + 2j], [4 - 3j]], dtype=np.complex128)
    b = np.array([[2 - 1j, -3 + 2j, 1 + 4j]], dtype=np.complex128)
    s = np.array([[1 + 2j, -2 + 1j, 3 - 1j], [-1 - 2j, 2 + 3j, 4 + 1j]], dtype=np.complex128)
    op = ms.mint.mul if name == 'mul' else ms.mint.div
    actual = _gradients(op, ms.Tensor(a, dtype), ms.Tensor(b, dtype), ms.Tensor(s, dtype), wrt)
    dx = (s * np.conj(b)).sum(axis=1, keepdims=True) if name == 'mul' else (s / np.conj(b)).sum(axis=1, keepdims=True)
    dy = ((s * np.conj(a)).sum(axis=0, keepdims=True) if name == 'mul'
          else (-s * np.conj(a / b ** 2)).sum(axis=0, keepdims=True))
    expected = (dx, dy) if wrt == 'both' else (dx,) if wrt == 'input' else (dy,)
    tolerance = 1e-6 if dtype == ms.complex64 else 1e-12
    for result, reference in zip(actual, expected):
        assert result.dtype == dtype
        np.testing.assert_allclose(result.asnumpy(), reference, rtol=tolerance, atol=tolerance)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('name', ['mul', 'div'])
@pytest.mark.parametrize('real_input', [True, False])
def test_mul_div_mixed_complex_gradient(name, real_input):
    """
    Feature: Mixed real and complex Mul/Div gradients.
    Description: Project the real input gradient while preserving the complex gradient.
    Expectation: Gradient dtype and real projection match the analytical VJP.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    a = np.array([2., 3.], np.float32) if real_input else np.array([2 + 1j, 3 - 2j], np.complex64)
    b = np.array([4 - 2j, 5 + 1j], np.complex64) if real_input else np.array([4., 5.], np.float32)
    s = np.array([1 + 2j, -2 + 3j], np.complex64)
    op = ms.mint.mul if name == 'mul' else ms.mint.div
    x, y = ms.Tensor(a), ms.Tensor(b)
    actual = _gradients(op, x, y, ms.Tensor(s), 'both')
    expected = [s * np.conj(b), s * np.conj(a)] if name == 'mul' else [s / np.conj(b), -s * np.conj(a / b ** 2)]
    expected[0 if real_input else 1] = expected[0 if real_input else 1].real
    for result, reference, tensor in zip(actual, expected, (x, y)):
        assert result.dtype == tensor.dtype
        np.testing.assert_allclose(result.asnumpy(), reference, rtol=1e-6, atol=1e-6)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.float32, ms.float64])
@pytest.mark.parametrize('name', ['mul', 'div'])
def test_mul_div_real_gradient_regression(dtype, name):
    """
    Feature: Real Mul/Div gradient regression.
    Description: Preserve real-valued gradients after complex conjugation handling changes.
    Expectation: Both real input gradients agree with analytical derivatives.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    a, b, s = np.array([2., 3.]), np.array([4., 5.]), np.array([1., -2.])
    op = ms.mint.mul if name == 'mul' else ms.mint.div
    actual = _gradients(op, ms.Tensor(a, dtype), ms.Tensor(b, dtype), ms.Tensor(s, dtype), 'both')
    expected = (s * b, s * a) if name == 'mul' else (s / b, -s * a / b ** 2)
    for result, reference in zip(actual, expected):
        assert result.dtype == dtype
        np.testing.assert_allclose(result.asnumpy(), reference, rtol=1e-6)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.complex64, ms.complex128])
@pytest.mark.parametrize('name', ['mul', 'div'])
@pytest.mark.parametrize('component', ['real', 'imag'])
def test_complex_mul_div_second_order(dtype, name, component):
    """
    Feature: Complex Mul/Div second derivatives.
    Description: Differentiate real and imaginary projections of a first gradient.
    Expectation: Non-real second sensitivities preserve their sign and conjugation.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.array([1 + 2j, 4 - 3j, -2 + 1j], np.complex128)
    def forward(z):
        output = ms.mint.mul(z, z) if name == 'mul' else ms.mint.div(ms.Tensor(np.ones(3), dtype), z)
        return output.real().sum()
    first = ms.grad(forward)
    second = ms.grad(lambda z: getattr(first(z), component)().sum())(ms.Tensor(values, dtype))
    expected = np.full(3, 2., np.complex128) if name == 'mul' else np.conj(2 / values ** 3)
    if component == 'imag':
        expected *= -1j
    assert second.dtype == dtype
    np.testing.assert_allclose(second.asnumpy(), expected, rtol=1e-6 if dtype == ms.complex64 else 1e-12)
