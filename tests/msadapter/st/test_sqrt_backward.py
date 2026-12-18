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
"""Check FP32 square-root derivatives on Ascend."""
import os

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from mindspore.common.api import _pynative_executor
from tests.mark_utils import arg_mark


@pytest.fixture(name="device", scope="module")
def ascend_device() -> str:
    """Select the assigned NPU before allocating inputs."""
    card = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", card)
    ms.set_context(mode=ms.PYNATIVE_MODE)
    return f"npu:{card}"


@pytest.fixture(autouse=True)
def grad_context():
    """Isolate both the PyNative recording flag and the Adapter gradient mode."""
    previous = _pynative_executor.grad_flag()
    try:
        _pynative_executor.set_grad_flag(True)
        with msa.enable_grad():
            yield
    finally:
        _pynative_executor.set_grad_flag(previous)


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_sqrt_backward_rounding(device):
    """
    Feature: MSAdapter sqrt backward.
    Description: Differentiate positive FP32 samples with nonuniform sensitivities.
    Expectation: Division by twice the saved output matches PyTorch before BF16 rounding.
    """
    rng = np.random.default_rng(20261215)
    values = rng.uniform(0.001, 5.0, 16384).astype(np.float32)
    upstream = rng.standard_normal(values.shape, dtype=np.float32)
    x = msa.tensor(values).to(device).requires_grad_()
    grad = msa.tensor(upstream).to(device)
    y = x.sqrt()
    (dx,) = msa.autograd.grad(y, (x,), grad)
    expected = grad / (y.detach() + y.detach())
    assert dx.dtype == msa.float32 and dx.device == x.device
    np.testing.assert_array_equal(dx.asnumpy(), expected.asnumpy())


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_sqrt_double_backward(device):
    """
    Feature: Higher derivatives of MSAdapter sqrt.
    Description: Differentiate the first derivative of the functional form on positive inputs.
    Expectation: The saved result stays connected to the input.
    """
    values = np.array([0.25, 1., 2., 4.], dtype=np.float32)
    x = msa.tensor(values).to(device).requires_grad_()
    (dx,) = msa.autograd.grad(msa.sqrt(x).sum(), (x,), create_graph=True)
    (ddx,) = msa.autograd.grad(dx.sum(), (x,))
    np.testing.assert_allclose(ddx.asnumpy(), -0.25 * values ** -1.5, rtol=1e-5)


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_sqrt_inference_out(device):
    """
    Feature: MSAdapter sqrt output buffers.
    Description: Supply an output buffer while gradient recording is disabled.
    Expectation: Both calls return the correct values without a gradient graph.
    """
    x = msa.tensor([0., 1., 4.]).to(device).requires_grad_()
    out = msa.zeros_like(x)
    with msa.no_grad():
        result = msa.sqrt(x)
        msa.sqrt(x, out=out)
    assert not result.requires_grad
    np.testing.assert_array_equal(result.asnumpy(), [0., 1., 2.])
    np.testing.assert_array_equal(out.asnumpy(), result.asnumpy())
