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
"""Real Ascend Linear initialization, forward and backward device regression."""

# Version assertions intentionally verify the native inplace mutation contract.
# pylint: disable=protected-access

import math
import os

import numpy as np
import pytest
import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@pytest.fixture(name="ascend_device", scope="module")
def configure_ascend_device():
    """Configure the worker device once, before the runtime is initialized."""
    device_id = int(os.environ.get('DEVICE_ID', '0'))
    ms.set_device('Ascend', device_id)
    return f'npu:{device_id}'


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
@pytest.mark.parametrize('device_kind', ['default', 'string', 'object'])
@pytest.mark.parametrize('dtype', [msa.float32, msa.float16])
@pytest.mark.parametrize('bias', [False, True])
def test_linear_ascend_device_and_gradients(device_kind, dtype, bias, ascend_device):
    """
    Feature: Linear device and dtype construction on Ascend.
    Description: Exercise default/explicit devices, FP32/FP16 and bias settings with real initialization and backward.
    Expectation: Parameters stay on Ascend with bounded initialization and match NumPy forward/gradient references.
    """
    device = {'default': None, 'string': ascend_device, 'object': msa.device(ascend_device)}[device_kind]
    layer = msa.nn.Linear(3, 2, device=device, dtype=dtype, bias=bias)
    values = np.array([[0.5, 1., -0.5], [1., -1., 0.25]], dtype=np.float32)
    inputs = msa.Tensor(values, dtype=dtype).to(ascend_device).requires_grad_(True)
    ms.runtime.synchronize()
    weights = layer.weight.asnumpy().astype(np.float32)
    bound = 1 / math.sqrt(3)
    parameters = [layer.weight] + ([layer.bias] if bias else [])
    for parameter in parameters:
        assert str(parameter.device) == str(inputs.device)
        assert parameter.dtype == dtype
        assert parameter.requires_grad
        initial = parameter.asnumpy()
        assert np.isfinite(initial).all()
        assert (np.abs(initial) <= bound + 1e-3).all()
    expected = values @ weights.T
    if bias:
        expected += layer.bias.asnumpy().astype(np.float32)
    else:
        assert layer.bias is None
    output = layer(inputs)
    output.sum().backward()
    ms.runtime.synchronize()
    np.testing.assert_allclose(output.asnumpy(), expected, rtol=1e-2, atol=2e-3)
    np.testing.assert_allclose(layer.weight.grad.asnumpy(), np.tile(values.sum(axis=0), (2, 1)), atol=2e-3)
    np.testing.assert_allclose(inputs.grad.asnumpy(), np.tile(weights.sum(axis=0), (2, 1)), rtol=1e-2, atol=2e-3)
    if bias:
        np.testing.assert_array_equal(layer.bias.grad.asnumpy(), np.full((2,), 2))


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
@pytest.mark.parametrize('bias', [False, True])
def test_meta_linear_initialization_and_explicit_npu_parameters(bias, ascend_device):
    """
    Feature: Meta Linear initialization and subsequent real-device initialization.
    Description: Check RNG state on meta, then explicitly replace parameters by NPU storage and initialize again.
    Expectation: Meta initialization does not consume RNG; real parameters receive bounded values and valid gradients.
    """
    generator = msa.Generator().manual_seed(7)
    generator_state = generator.get_state().asnumpy().copy()
    default_state = msa.get_rng_state().asnumpy().copy()
    numpy_state = np.random.get_state()
    layer = msa.nn.Linear(3, 2, device='meta', bias=bias)
    weight = layer.weight
    version = weight._version
    assert msa.nn.init.uniform_(weight, -0.5, 0.5, generator=generator) is weight
    ms.runtime.synchronize()
    assert weight._version == version + 1
    for parameter in layer.parameters():
        assert parameter.device.type == 'meta'
        assert parameter.data_ptr() == 0
        assert parameter.requires_grad
    np.testing.assert_array_equal(generator.get_state().asnumpy(), generator_state)
    np.testing.assert_array_equal(msa.get_rng_state().asnumpy(), default_state)
    actual_numpy_state = np.random.get_state()
    assert actual_numpy_state[0] == numpy_state[0]
    np.testing.assert_array_equal(actual_numpy_state[1], numpy_state[1])
    assert actual_numpy_state[2:] == numpy_state[2:]

    # Explicit replacement is not coverage of Module.to_empty or distributed materialization.
    layer.weight = msa.nn.Parameter(msa.empty((2, 3), device=ascend_device))
    if bias:
        layer.bias = msa.nn.Parameter(msa.empty((2,), device=ascend_device))
    layer.reset_parameters()
    inputs = msa.Tensor(np.ones((2, 3), dtype=np.float32)).to(ascend_device).requires_grad_(True)
    output = layer(inputs)
    output.sum().backward()
    ms.runtime.synchronize()
    weights = layer.weight.asnumpy()
    expected = np.ones((2, 3), dtype=np.float32) @ weights.T
    if bias:
        expected += layer.bias.asnumpy()
        np.testing.assert_array_equal(layer.bias.grad.asnumpy(), np.full((2,), 2))
    for parameter in layer.parameters():
        assert parameter.device.type == 'npu'
        assert np.isfinite(parameter.asnumpy()).all()
        assert (np.abs(parameter.asnumpy()) <= 1 / math.sqrt(3) + 1e-6).all()
    np.testing.assert_allclose(output.asnumpy(), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(layer.weight.grad.asnumpy(), np.full((2, 3), 2))
    np.testing.assert_allclose(inputs.grad.asnumpy(), np.tile(weights.sum(axis=0), (2, 1)), atol=1e-6)
