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
"""Ascend regression tests for the FP32 rsqrt backward rounding order."""
import os

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


def _ascend_device():
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device_id)
    ms.set_context(mode=ms.PYNATIVE_MODE)
    return f"npu:{device_id}"


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_rsqrt_fp32_backward_order():
    """
    Feature: MSAdapter rsqrt backward on Ascend.
    Description: Check nonuniform sensitivities and replay PyTorch RMS normalization samples.
    Expectation: The cube is rounded before it is multiplied by the scaled sensitivity.
    """
    device = _ascend_device()
    x = msa.tensor(np.linspace(0.01, 3.0, 1024, dtype=np.float32)).to(device).requires_grad_(True)
    upstream = np.linspace(-0.7, 1.0, 1024, dtype=np.float32)
    y = msa.rsqrt(x)
    (dx,) = msa.autograd.grad(y, (x,), msa.tensor(upstream).to(device))
    r = y.detach().asnumpy()
    expected = (-0.5 * upstream) * ((r * r) * r)
    assert dx.dtype == msa.float32 and dx.device == x.device
    np.testing.assert_array_equal(dx.asnumpy(), expected)

    # PyTorch FP32 rsqrt inputs, upstream gradients and VJPs captured before any BF16 cast.
    # Each sample differs from the native Ascend backward by at least one ULP.
    values = [0.07383776, 0.1452667, 0.001459203, 0.022532655]
    upstream = [-0.005091102, -0.0017673583, 0.004802247, -0.017405447]
    reference = np.array([0.12687148, 0.015960464, -43.07655, 2.5729818], dtype=np.float32)
    x = msa.tensor(np.array(values, dtype=np.float32)).to(device).requires_grad_(True)
    grad = msa.tensor(np.array(upstream, dtype=np.float32)).to(device)
    assert x.device.type == "npu", f"Expected NPU input, got {x.device}"
    (dx,) = msa.autograd.grad(msa.rsqrt(x), (x,), grad)
    np.testing.assert_array_equal(dx.asnumpy(), reference)


@pytest.mark.parametrize("dtype", [msa.float16, msa.bfloat16])
@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_rsqrt_low_precision_sensitivity(dtype):
    """
    Feature: FP32 rsqrt backward with a lower-precision upstream gradient.
    Description: Scale small sensitivities including the smallest positive FP16 subnormal.
    Expectation: The gradient is computed in FP32 without premature underflow.
    """
    device = _ascend_device()
    x = msa.tensor([1.0, 0.25], dtype=msa.float32).to(device).requires_grad_(True)
    grad = msa.tensor([2.0 ** -24, 2.0 ** -14 + 2.0 ** -24], dtype=msa.float32).to(device).to(dtype)
    assert x.device.type == "npu", f"Expected NPU input, got {x.device}"
    (dx,) = msa.autograd.grad(msa.rsqrt(x), (x,), grad)
    assert dx.dtype == msa.float32, f"Expected FP32 gradient, got {dx.dtype}"
    np.testing.assert_array_equal(dx.asnumpy(), grad.float().asnumpy() * np.array([-0.5, -4.0], dtype=np.float32))


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_rsqrt_double_backward():
    """
    Feature: Higher-order derivatives of MSAdapter rsqrt.
    Description: Differentiate the first derivative on positive FP32 inputs.
    Expectation: The saved output remains connected to the input for the second derivative.
    """
    device = _ascend_device()
    values = np.array([0.25, 1.0, 2.0, 4.0], dtype=np.float32)
    x = msa.tensor(values).to(device).requires_grad_(True)
    (dx,) = msa.autograd.grad(msa.rsqrt(x).sum(), (x,), create_graph=True)
    assert dx.requires_grad, f"Expected differentiable gradient, got requires_grad={dx.requires_grad}"
    (ddx,) = msa.autograd.grad(dx.sum(), (x,))
    np.testing.assert_allclose(ddx.asnumpy(), 0.75 * values ** -2.5, rtol=1e-5)


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_rsqrt_no_grad_and_out():
    """
    Feature: MSAdapter rsqrt inference and output buffer.
    Description: Compute rsqrt without recording gradients, with and without a supplied buffer.
    Expectation: Preserve the forward values and populate the supplied buffer.
    """
    device = _ascend_device()
    x = msa.tensor([1.0, 4.0, 16.0]).to(device).requires_grad_(True)
    out = msa.zeros_like(x)
    with msa.no_grad():
        y = msa.rsqrt(x)
        result = msa.rsqrt(x, out=out)
    assert not y.requires_grad
    expected = [1.0, 0.5, 0.25]
    np.testing.assert_array_equal(y.asnumpy(), expected)
    np.testing.assert_array_equal(result.asnumpy(), expected)
    np.testing.assert_array_equal(out.asnumpy(), expected)
