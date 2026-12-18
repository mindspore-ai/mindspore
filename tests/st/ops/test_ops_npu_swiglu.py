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
"""Normal ST for the dedicated Ascend SwiGLU public forward and backward APIs."""
import inspect
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, mint, ops
from mindspore.mint.npu import npu_swiglu, npu_swiglu_backward
from tests.mark_utils import arg_mark


@pytest.fixture(autouse=True)
def pynative_context():
    """Select the execution mode supported by the public APIs."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")


def reference(input_data, sensitivity, dim):
    """Evaluate SwiGLU and its sensitivity-weighted derivative independently."""
    first, second = np.split(input_data, 2, axis=dim)
    sigmoid = 1.0 / (1.0 + np.exp(-first))
    output = first * sigmoid * second
    first_grad = sensitivity * second * sigmoid * (1.0 + first * (1.0 - sigmoid))
    second_grad = sensitivity * first * sigmoid
    return output, np.concatenate((first_grad, second_grad), axis=dim)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.float32, ms.float16, ms.bfloat16])
@pytest.mark.parametrize('shape,dim', [((8,), -1), ((4, 6), 0), ((6, 2), -2),
                                     ((2, 6, 4), 1), ((2, 3, 8), -1),
                                     ((1, 1, 1, 1, 1, 1, 1, 8), -1)])
def test_npu_swiglu_forward_backward(dtype, shape, dim):
    """
    Feature: mint.npu.npu_swiglu and mint.npu.npu_swiglu_backward.
    Description: Check split axes, floating dtypes, explicit backward and automatic differentiation.
    Expectation: Output and both input gradients have the expected shapes, dtypes and numerical values.
    """
    rng = np.random.default_rng(42)
    input_tensor = Tensor(rng.uniform(-2.0, 2.0, shape).astype(np.float32), dtype)
    expected_shape = list(shape)
    expected_shape[dim] //= 2
    sensitivity = Tensor(rng.uniform(-1.0, 1.0, expected_shape).astype(np.float32), dtype)
    # Compute the reference from actual rounded inputs, including bfloat16 rounding.
    expected_output, expected_gradient = reference(input_tensor.astype(ms.float32).asnumpy(),
                                                   sensitivity.astype(ms.float32).asnumpy(), dim)
    output = npu_swiglu(input_tensor, dim=dim)
    explicit_gradient = npu_swiglu_backward(sensitivity, input_tensor, dim=dim)
    automatic_gradient = ops.GradOperation(sens_param=True)(lambda x: npu_swiglu(x, dim))(
        input_tensor, sensitivity)
    tolerance = 1e-5 if dtype == ms.float32 else (1e-2 if dtype == ms.bfloat16 else 3e-3)
    assert output.shape == tuple(expected_shape) and output.dtype == dtype
    np.testing.assert_allclose(output.astype(ms.float32).asnumpy(), expected_output,
                               rtol=tolerance, atol=tolerance)
    for gradient in (explicit_gradient, automatic_gradient):
        assert gradient.shape == shape and gradient.dtype == dtype
        np.testing.assert_allclose(gradient.astype(ms.float32).asnumpy(), expected_gradient,
                                   rtol=tolerance, atol=tolerance)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_swiglu_public_contract():
    """
    Feature: Public SwiGLU imports, signatures and defaults.
    Description: Call both public APIs using documented keywords and omitted dim.
    Expectation: Public objects, defaults, output values and input-gradient values are correct.
    """
    assert mint.npu.npu_swiglu is npu_swiglu
    assert mint.npu.npu_swiglu_backward is npu_swiglu_backward
    assert 'npu_swiglu' in mint.npu.__all__ and 'npu_swiglu_backward' not in mint.npu.__all__
    assert str(inspect.signature(npu_swiglu)) == '(input, dim=-1)'
    assert str(inspect.signature(npu_swiglu_backward)) == '(grad_output, input, dim=-1)'
    input_tensor = Tensor(np.linspace(-1, 1, 32, dtype=np.float32).reshape(2, 16))
    sensitivity = Tensor(np.linspace(-0.75, 0.75, 16, dtype=np.float32).reshape(2, 8))
    output = mint.npu.npu_swiglu(input=input_tensor)
    gradient = mint.npu.npu_swiglu_backward(grad_output=sensitivity, input=input_tensor)
    expected = reference(input_tensor.asnumpy(), sensitivity.asnumpy(), -1)
    np.testing.assert_allclose(output.asnumpy(), expected[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gradient.asnumpy(), expected[1], rtol=1e-5, atol=1e-6)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('shape,dim', [((2, 8), 2), ((2, 8), -3), ((2, 7), -1),
                                     ((), -1), ((1,) * 9, -1)])
def test_npu_swiglu_invalid_shape_or_dim(shape, dim):
    """
    Feature: SwiGLU shape and axis validation.
    Description: Supply an invalid rank, split dimension or odd split length.
    Expectation: Infer raises ValueError before executing an unsupported kernel.
    """
    with pytest.raises(ValueError):
        npu_swiglu(Tensor(np.ones(shape, np.float32)), dim)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype', [ms.int32, ms.float64])
def test_npu_swiglu_unsupported_dtype(dtype):
    """
    Feature: SwiGLU supported dtype contract.
    Description: Supply an integer or double-precision input tensor.
    Expectation: Infer raises TypeError without a floating dtype conversion.
    """
    with pytest.raises(TypeError):
        npu_swiglu(Tensor(np.ones((2, 8)), dtype))
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dim', [None, 'last'])
def test_npu_swiglu_invalid_dim_type(dim):
    """
    Feature: SwiGLU scalar argument type.
    Description: Supply a non-integer split dimension.
    Expectation: The public API raises TypeError.
    """
    with pytest.raises(TypeError):
        npu_swiglu(Tensor(np.ones((2, 8), np.float32)), dim)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('gradient_shape', [(2, 8), (4,), (2, 3)])
def test_npu_swiglu_backward_invalid_shape(gradient_shape):
    """
    Feature: Explicit SwiGLU backward shape validation.
    Description: Supply a sensitivity that differs from the forward output shape.
    Expectation: Infer raises ValueError.
    """
    with pytest.raises(ValueError):
        npu_swiglu_backward(Tensor(np.ones(gradient_shape, np.float32)), Tensor(np.ones((2, 8), np.float32)))
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_swiglu_backward_invalid_dtype():
    """
    Feature: Explicit SwiGLU backward dtype validation.
    Description: Supply a float16 sensitivity and float32 original input.
    Expectation: Infer raises TypeError because the tensor dtypes must match.
    """
    with pytest.raises(TypeError):
        npu_swiglu_backward(Tensor(np.ones((2, 4)), ms.float16), Tensor(np.ones((2, 8)), ms.float32))
        ms.runtime.synchronize()
