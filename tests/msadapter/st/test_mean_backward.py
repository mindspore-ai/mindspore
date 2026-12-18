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
"""Check FP32 reduction gradients on Ascend."""
import os

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@pytest.fixture(name="device", scope="module")
def ascend_device() -> str:
    """Select the assigned NPU before allocating inputs."""
    card = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", card)
    ms.set_context(mode=ms.PYNATIVE_MODE)
    return f"npu:{card}"


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("dim,keepdim,grad_shape", [
    (-1, False, (2, 3, 1)), ((0, -1), True, (1, 3, 1)), ((0, 2), False, (1, 3, 1)),
    (None, False, (1, 1, 1)), ((), False, (1, 1, 1)), ([], True, (1, 1, 1)),
    (np.int32(0), False, (1, 3, 3584)), (np.int64(-1), False, (2, 3, 1)),
])
def test_mean_backward_rounding(device, dim, keepdim, grad_shape):
    """
    Feature: MSAdapter mean backward.
    Description: Reduce over Python and NumPy axes, multiple axes, omitted axes and empty axis sequences.
    Expectation: Each gradient is the sensitivity divided by the number of reduced elements.
    """
    shape = (2, 3, 3584)
    x = msa.tensor(np.ones(shape, np.float32)).to(device).requires_grad_()
    y = x.mean(dim, keepdim)
    assert tuple(y.shape) == (grad_shape if keepdim else tuple(n for n in grad_shape if n != 1))
    count = int(np.prod(shape) // np.prod(grad_shape))
    upstream = np.random.default_rng(20261215).standard_normal(tuple(y.shape), dtype=np.float32)
    grad = msa.tensor(upstream).to(device)
    (dx,) = msa.autograd.grad(y, (x,), grad)
    expected = (grad / count).asnumpy().reshape(grad_shape)
    assert dx.dtype == msa.float32 and dx.device == x.device
    np.testing.assert_array_equal(dx.asnumpy(), np.broadcast_to(expected, shape))


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("dtype", [msa.float16, msa.bfloat16])
def test_mean_low_precision_sensitivity(device, dtype):
    """
    Feature: FP32 mean backward with an explicit low-precision sensitivity.
    Description: Differentiate a three-element reduction with FP16 or BF16 upstream gradients.
    Expectation: Division happens in FP32 rather than rounding the quotient to the sensitivity dtype.
    """
    x = msa.tensor([[1., 2., 3.]]).to(device).requires_grad_()
    grad = msa.tensor([1.]).to(device).to(dtype)
    (dx,) = msa.autograd.grad(msa.mean(x, dim=-1), (x,), grad)
    assert dx.dtype == msa.float32
    np.testing.assert_array_equal(dx.asnumpy(), np.full((1, 3), 1 / 3, dtype=np.float32))


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_mean_gradient_shape_and_inference(device):
    """
    Feature: MSAdapter mean forward and backward.
    Description: Reduce noncontiguous axes and call the functional form inside no_grad.
    Expectation: The input gradient has the original shape and inference preserves the requested dtype.
    """
    values = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    x = msa.tensor(values).to(device).requires_grad_()
    y = msa.mean(x, dim=(0, 2))
    y.sum().backward()
    np.testing.assert_array_equal(y.detach().asnumpy(), values.mean(axis=(0, 2)))
    np.testing.assert_array_equal(x.grad.asnumpy(), np.full_like(values, 0.125))
    with msa.no_grad():
        out = msa.mean(x, dim=-1, dtype=msa.float32)
    assert not out.requires_grad
    np.testing.assert_array_equal(out.asnumpy(), values.mean(axis=-1))
