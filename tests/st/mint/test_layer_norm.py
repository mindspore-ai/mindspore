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
"""Public mint.layer_norm optional affine and argument contracts."""
import numpy as np
import pytest

import mindspore as ms
from mindspore import mint
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=0.2)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.bfloat16])
@pytest.mark.parametrize('affine', ['none', 'weight', 'bias', 'both'])
def test_layer_norm_optional_affine(dtype, affine):
    """
    Feature: mint.layer_norm.
    Description: Normalize multiple trailing dimensions with independent optional affine inputs.
    Expectation: Preserve shape/dtype and match layer normalization.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor(np.arange(24).reshape((2, 3, 4)) / 8, dtype)
    weight = ms.Tensor(np.linspace(0.5, 1.5, 12).reshape(3, 4), dtype) if affine in ('weight', 'both') else None
    bias = ms.Tensor(np.linspace(-0.25, 0.25, 12).reshape(3, 4), dtype) if affine in ('bias', 'both') else None
    values = x.float().asnumpy()
    mean = values.mean(axis=(-2, -1), keepdims=True)
    expected = (values - mean) / np.sqrt(values.var(axis=(-2, -1), keepdims=True) + 1e-4)
    if weight is not None:
        expected *= weight.float().asnumpy()
    if bias is not None:
        expected += bias.float().asnumpy()
    output = mint.layer_norm(input=x, normalized_shape=[3, 4], weight=weight, bias=bias, eps=1e-4,
                             cudnn_enable=False)
    assert output.shape == x.shape
    assert output.dtype == dtype
    tolerance = 2e-2 if dtype == ms.bfloat16 else 2e-3 if dtype == ms.float16 else 1e-5
    np.testing.assert_allclose(output.float().asnumpy(), expected, rtol=tolerance, atol=tolerance)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=0.2)
@pytest.mark.parametrize('affine', ['none', 'weight', 'bias', 'both'])
def test_layer_norm_optional_backward(affine):
    """
    Feature: mint.layer_norm backward.
    Description: Differentiate omitted and supplied affine inputs with nonuniform sensitivity.
    Expectation: Input and affine gradients match the analytic derivative.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.arange(24, dtype=np.float32).reshape((2, 3, 4)) / 8
    weight = np.linspace(0.5, 1.5, 4, dtype=np.float32)
    bias = np.linspace(-0.25, 0.25, 4, dtype=np.float32)
    sensitivity = np.linspace(-1, 1, 24, dtype=np.float32).reshape((2, 3, 4))
    has_weight, has_bias = affine in ('weight', 'both'), affine in ('bias', 'both')
    args = [ms.Tensor(values)]
    if has_weight:
        args.append(ms.Tensor(weight))
    if has_bias:
        args.append(ms.Tensor(bias))

    def loss(*inputs):
        gamma = inputs[1] if has_weight else None
        beta = inputs[-1] if has_bias else None
        return (mint.layer_norm(inputs[0], (4,), gamma, beta, 1e-4, True) * ms.Tensor(sensitivity)).sum()

    grads = ms.grad(loss, grad_position=tuple(range(len(args))))(*args)
    if len(args) == 1:
        grads = (grads,)
    centered = values - values.mean(axis=-1, keepdims=True)
    inv = 1 / np.sqrt(values.var(axis=-1, keepdims=True) + 1e-4)
    scaled = sensitivity * weight if has_weight else sensitivity
    expected_x = inv * (scaled - scaled.mean(axis=-1, keepdims=True)
                        - centered * inv ** 2 * (scaled * centered).mean(axis=-1, keepdims=True))
    np.testing.assert_allclose(grads[0].asnumpy(), expected_x, rtol=1e-4, atol=1e-5)
    if has_weight:
        expected_weight = (sensitivity * centered * inv).sum(axis=(0, 1))
        np.testing.assert_allclose(grads[1].asnumpy(), expected_weight, rtol=1e-4, atol=1e-5)
    if has_bias:
        np.testing.assert_allclose(grads[-1].asnumpy(), sensitivity.sum(axis=(0, 1)), rtol=1e-4, atol=1e-5)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=0.2)
@pytest.mark.parametrize('kwargs,error', [
    ({'normalized_shape': 4}, TypeError),
    ({'normalized_shape': None}, TypeError),
    ({'normalized_shape': ()}, ValueError),
    ({'normalized_shape': (3,)}, ValueError),
    ({'normalized_shape': (4,), 'cudnn_enable': 1}, TypeError),
    ({'normalized_shape': (4,), 'cudnn_enable': None}, TypeError),
    ({'normalized_shape': (4,), 'eps': None}, TypeError),
])
def test_layer_norm_invalid_arguments(kwargs, error):
    """
    Feature: mint.layer_norm public arguments.
    Description: Reject invalid normalization shapes and scalar parameter types.
    Expectation: Raise the documented error before or during synchronization.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor(np.arange(24, dtype=np.float32).reshape((2, 3, 4)))
    ms.runtime.synchronize()
    with pytest.raises(error):
        mint.layer_norm(x, **kwargs)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=0.2)
@pytest.mark.parametrize('affine', ['none', 'both'])
def test_layer_norm_second_order(affine):
    """
    Feature: mint.layer_norm second derivative.
    Description: Differentiate the input gradient with a nonuniform second sensitivity.
    Expectation: Match a double precision finite difference of the analytic first derivative.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    rng = np.random.RandomState(313)
    values = rng.normal(size=(2, 3, 4)).astype(np.float32)
    sensitivity = rng.normal(size=(2, 3, 4)).astype(np.float32)
    second_sensitivity = rng.normal(size=(2, 3, 4)).astype(np.float32)
    weight = np.array([0.7, 1.3, -0.5, 2.6], dtype=np.float32) if affine == 'both' else None
    gamma = ms.Tensor(weight) if weight is not None else None
    beta = ms.Tensor(np.zeros(4, dtype=np.float32)) if affine == 'both' else None

    def loss(x):
        return (mint.layer_norm(x, (4,), gamma, beta, 1e-4) * ms.Tensor(sensitivity)).sum()

    first_grad = ms.grad(loss)

    def second_loss(x):
        return (first_grad(x) * ms.Tensor(second_sensitivity)).sum()

    actual = ms.grad(second_loss)(ms.Tensor(values))

    def reference(x):
        centered = x - x.mean(axis=-1, keepdims=True)
        inv = 1 / np.sqrt(x.var(axis=-1, keepdims=True) + 1e-4)
        scaled = sensitivity.astype(np.float64)
        if weight is not None:
            scaled = scaled * weight
        dx = inv * (scaled - scaled.mean(axis=-1, keepdims=True)
                    - centered * inv ** 2 * (scaled * centered).mean(axis=-1, keepdims=True))
        return (dx * second_sensitivity).sum()

    expected = np.empty_like(values)
    step = 1e-5
    for index in np.ndindex(values.shape):
        plus, minus = values.astype(np.float64), values.astype(np.float64)
        plus[index] += step
        minus[index] -= step
        expected[index] = (reference(plus) - reference(minus)) / (2 * step)
    np.testing.assert_allclose(actual.asnumpy(), expected, rtol=5e-4, atol=5e-5)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=0.2)
@pytest.mark.parametrize('eps', [1, True, False])
def test_layer_norm_numeric_eps(eps):
    """
    Feature: mint.layer_norm eps.
    Description: Accept integer and boolean numbers through the scalar-to-float contract.
    Expectation: Match normalization with the corresponding floating epsilon.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = np.arange(24, dtype=np.float32).reshape((2, 3, 4)) / 10
    output = mint.layer_norm(ms.Tensor(values), (4,), eps=eps)
    expected = (values - values.mean(axis=-1, keepdims=True)) / np.sqrt(
        values.var(axis=-1, keepdims=True) + float(eps))
    np.testing.assert_allclose(output.asnumpy(), expected, rtol=1e-4, atol=1e-5)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=0.2)
def test_layer_norm_unused_second_gradient():
    """
    Feature: mint.layer_norm second derivative of the bias gradient.
    Description: Use only db after requesting all first gradients for zero variance and eps=0.
    Expectation: Return the broadcast bias sensitivity without evaluating unused nonfinite terms.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor(np.ones((2, 4), dtype=np.float32))
    dy = ms.Tensor(np.arange(8, dtype=np.float32).reshape((2, 4)))
    weight = ms.Tensor(np.ones(4, dtype=np.float32))
    bias = ms.Tensor(np.zeros(4, dtype=np.float32))
    sensitivity = ms.Tensor(np.arange(1, 5, dtype=np.float32))

    def loss(value, grad, gamma, beta):
        return (mint.layer_norm(value, (4,), gamma, beta, 0.) * grad).sum()

    first_grad = ms.grad(loss, grad_position=(0, 2, 3))

    def objective(value, grad, gamma, beta):
        return (first_grad(value, grad, gamma, beta)[2] * sensitivity).sum()

    actual = ms.grad(objective, grad_position=1)(x, dy, weight, bias)
    expected = np.broadcast_to(np.arange(1, 5, dtype=np.float32), (2, 4))
    np.testing.assert_array_equal(actual.asnumpy(), expected)
