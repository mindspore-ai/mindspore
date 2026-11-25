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
"""Tests for the standalone Ascend custom RMS normalization API."""
import inspect
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, mint
from mindspore.graph.api import _pynative_executor
from tests.mark_utils import arg_mark


@pytest.fixture(autouse=True)
def pynative_context():
    """Use the execution mode supported by the new API."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")


def reference(input_data, gamma, epsilon):
    """Compute forward and unit-sensitivity backward in float32."""
    axes = tuple(range(input_data.ndim - gamma.ndim, input_data.ndim))
    outer = tuple(range(input_data.ndim - gamma.ndim))
    rstd = 1.0 / np.sqrt(np.mean(input_data ** 2, axis=axes, keepdims=True) + epsilon)
    y = input_data * rstd * gamma
    dx = gamma * rstd - input_data * rstd ** 3 * np.mean(gamma * input_data, axis=axes, keepdims=True)
    dgamma = np.sum(input_data * rstd, axis=outer) if outer else input_data * rstd
    return y, rstd, dx, dgamma


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype,gamma_dtype', [(ms.float16, ms.float16), (ms.float16, ms.float32),
                                             (ms.bfloat16, ms.bfloat16), (ms.bfloat16, ms.float32),
                                             (ms.float32, ms.float32)])
@pytest.mark.parametrize('shape,gamma_shape', [((3, 16), (16,)), ((2, 3, 16), (3, 16)), ((16,), (16,))])
def test_npu_rms_norm_forward_backward(dtype, gamma_dtype, shape, gamma_shape):
    """
    Feature: mint.npu.npu_rms_norm.
    Description: Verify both outputs and first-order gradients, including mixed dtypes.
    Expectation: Shapes, dtypes and values agree with the RMS normalization formula.
    """
    rng = np.random.default_rng(42)
    input_tensor = Tensor(rng.uniform(-1, 1, shape).astype(np.float32), dtype)
    gamma = Tensor(rng.uniform(0.5, 1.5, gamma_shape).astype(np.float32), gamma_dtype)
    input_np = input_tensor.astype(ms.float32).asnumpy()
    gamma_np = gamma.astype(ms.float32).asnumpy()
    y, rstd = mint.npu.npu_rms_norm(input=input_tensor, gamma=gamma)
    dx, dgamma = ms.grad(lambda x, g: mint.npu.npu_rms_norm(x, g)[0], (0, 1))(input_tensor, gamma)
    expected = reference(input_np, gamma_np, 1e-6)
    assert y.shape == shape and y.dtype == dtype
    assert rstd.shape == shape[:-len(gamma_shape)] + (1,) * len(gamma_shape)
    assert rstd.dtype == ms.float32
    assert dx.shape == shape and dx.dtype == dtype
    assert dgamma.shape == gamma_shape and dgamma.dtype == gamma_dtype
    for actual, expect in zip((y, rstd, dx, dgamma), expected):
        tol = 1e-5 if actual.dtype == ms.float32 else (1e-2 if actual.dtype == ms.bfloat16 else 2e-3)
        np.testing.assert_allclose(actual.astype(ms.float32).asnumpy(), expect, rtol=tol, atol=tol)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('epsilon', [0.0, 1e-12, 1e-6, 1.0, 2.0, 0, 2, True,
                                    0.12345678901234568, 1e-20, 10000000001.0])
def test_npu_rms_norm_epsilon(epsilon):
    """
    Feature: mint.npu.npu_rms_norm.
    Description: Cover epsilon values accepted by PTA beyond the old ops restriction.
    Expectation: The public API accepts zero and values greater than one.
    """
    input_tensor = Tensor(np.arange(32, dtype=np.float32).reshape(2, 16) + 1)
    gamma = Tensor(np.ones(16, dtype=np.float32))
    actual = mint.npu.npu_rms_norm(input_tensor, gamma, epsilon)
    expected = reference(input_tensor.asnumpy(), gamma.asnumpy(), epsilon)
    for result, expect in zip(actual, expected[:2]):
        np.testing.assert_allclose(result.asnumpy(), expect, rtol=1e-5, atol=1e-6)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_rms_norm_public_contract():
    """
    Feature: mint.npu.npu_rms_norm.
    Description: Verify public imports, signature and non-differentiable statistics.
    Expectation: The API has the PTA argument names and only y requires gradients.
    """
    from mindspore.mint.npu import npu_rms_norm
    assert mint.npu.npu_rms_norm is npu_rms_norm
    assert str(inspect.signature(npu_rms_norm)) == '(input, gamma, epsilon=1e-06)'
    input_tensor = Tensor(np.ones((2, 16), dtype=np.float32))
    input_tensor.requires_grad_()
    previous = _pynative_executor.grad_flag()
    try:
        _pynative_executor.set_grad_flag(True)
        y, rstd = npu_rms_norm(input_tensor, Tensor(np.ones(16, dtype=np.float32)))
        assert y._requires_grad  # pylint: disable=protected-access
        assert not rstd._requires_grad  # pylint: disable=protected-access
    finally:
        _pynative_executor.set_grad_flag(previous)
    assert 'npu_rms_norm' in mint.npu.__all__


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('dtype,gamma_dtype', [(ms.float64, ms.float64), (ms.int32, ms.int32),
                                             (ms.float32, ms.float16)])
def test_npu_rms_norm_unsupported_dtype(dtype, gamma_dtype):
    """
    Feature: mint.npu.npu_rms_norm.
    Description: Check unsupported types are rejected in infer.
    Expectation: Raise TypeError without running an unsupported kernel.
    """
    with pytest.raises(TypeError):
        mint.npu.npu_rms_norm(Tensor(np.ones((2, 16)), dtype), Tensor(np.ones(16), gamma_dtype))
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=1024)
def test_npu_rms_norm_noncontiguous_and_empty():
    """
    Feature: mint.npu.npu_rms_norm.
    Description: Check noncontiguous inputs and an empty batch.
    Expectation: Output values and empty output shapes are correct.
    """
    input_tensor = mint.transpose(Tensor(np.arange(32, dtype=np.float32).reshape(16, 2)), 0, 1)
    gamma = Tensor(np.ones(16, dtype=np.float32))
    y, rstd = mint.npu.npu_rms_norm(input_tensor, gamma)
    expected = reference(input_tensor.asnumpy(), gamma.asnumpy(), 1e-6)
    np.testing.assert_allclose(y.asnumpy(), expected[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(rstd.asnumpy(), expected[1], rtol=1e-5, atol=1e-6)
    y, rstd = mint.npu.npu_rms_norm(Tensor(np.empty((0, 16), np.float32)), gamma)
    assert y.shape == (0, 16) and rstd.shape == (0, 1)
    ms.runtime.synchronize()
