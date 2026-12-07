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
"""Ascend LayerNorm device, initialization and forward/backward regression."""

import os

import numpy as np
import pytest
import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
@pytest.mark.parametrize('device', [None, 'npu', msa.device('npu')])
@pytest.mark.parametrize('dtype', [msa.float32, msa.float16])
@pytest.mark.parametrize('affine,bias', [(False, False), (True, False), (True, True)])
def test_layernorm_device_initialization_and_gradients(device, dtype, affine, bias):
    """
    Feature: LayerNorm device construction and numerical behavior on Ascend.
    Description: Pass device before dtype positionally and run real FP32/FP16 initialization and weighted backward.
    Expectation: Ones/zeros are created on the requested device, and outputs and gradients match NumPy references.
    """
    device_id = int(os.environ.get('DEVICE_ID', '0'))
    ms.set_device('Ascend', device_id)
    ms.set_context(mode=ms.PYNATIVE_MODE)
    expected_device = msa.device('npu', device_id)
    eps = 1e-4
    layer = msa.nn.LayerNorm((2, 3), eps, affine, bias, device, dtype)
    values = np.array([[[0.5, 1., -0.5], [2., -1., 0.25]],
                       [[-0.25, 0.5, 2.], [1., -0.5, -1.]]], dtype=np.float32)
    coefficients = np.array([[[1., -0.5, 0.25], [0.5, 2., -1.]],
                             [[-1., 0.25, 2.], [0.5, -0.25, 1.]]], dtype=np.float32)
    inputs = msa.Tensor(values, dtype=dtype).to('npu').requires_grad_(True)
    upstream = msa.Tensor(coefficients, dtype=dtype).to('npu')
    output = layer(inputs)
    (output * upstream).sum().backward()
    ms.runtime.synchronize()

    inverse_std = 1. / np.sqrt(values.var(axis=(1, 2), keepdims=True) + eps)
    normalized = (values - values.mean(axis=(1, 2), keepdims=True)) * inverse_std
    expected_grad = inverse_std * (coefficients - coefficients.mean(axis=(1, 2), keepdims=True)
                                  - normalized * (coefficients * normalized).mean(axis=(1, 2), keepdims=True))
    tolerance = 5e-3 if dtype == msa.float16 else 1e-5
    assert inputs.device == expected_device
    assert output.device == expected_device
    assert output.dtype == dtype
    np.testing.assert_allclose(output.asnumpy(), normalized, rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(inputs.grad.asnumpy(), expected_grad, rtol=tolerance, atol=tolerance)
    if affine:
        assert layer.weight.device == expected_device
        assert layer.weight.dtype == dtype
        assert layer.weight.requires_grad
        np.testing.assert_array_equal(layer.weight.asnumpy(), np.ones((2, 3)))
        np.testing.assert_allclose(layer.weight.grad.asnumpy(), (coefficients * normalized).sum(axis=0),
                                   rtol=tolerance, atol=tolerance)
    else:
        assert layer.weight is None
    if affine and bias:
        assert layer.bias.device == expected_device
        assert layer.bias.dtype == dtype
        assert layer.bias.requires_grad
        np.testing.assert_array_equal(layer.bias.asnumpy(), np.zeros((2, 3)))
        np.testing.assert_allclose(layer.bias.grad.asnumpy(), coefficients.sum(axis=0),
                                   rtol=tolerance, atol=tolerance)
    else:
        assert layer.bias is None
