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
"""CPU table initialization and gradients across a CPU to Ascend copy."""

import os

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as torch
from tests.mark_utils import arg_mark


@pytest.fixture(autouse=True, scope="module")
def _ascend_device():
    """Use the card assigned by the test runner."""
    ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))


@pytest.mark.skipif(not os.getenv("MS_OP_PLUGIN_PATH"), reason="Requires the CPU op_plugin")
@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard")
def test_cpu_normal_generator():
    """
    Feature: CPU normal_ with an explicit or default generator.
    Description: Replay an odd-sized draw, including the cached normal sample.
    Expectation: Snapshots and clones replay the next draw and reseeding replays the first.
    """
    def sample(generator=None):
        data = torch.empty((3, 5), dtype=torch.float32, device="cpu")
        data.normal_(std=0.02, generator=generator)
        return data.numpy().copy()

    rng = torch.Generator(device="cpu").manual_seed(1729)
    initial = rng.get_state()
    first = sample(rng)
    # First row from a CPU torch.Generator with the same seed and float32 shape.
    np.testing.assert_allclose(first[0], [-0.022514798, -0.000113166, -0.027949279, 0.028728157, -0.002136146],
                               rtol=1e-6, atol=1e-9)
    saved = rng.get_state()
    clone = rng.clone_state()
    second = sample(rng)
    assert not np.array_equal(first, second)
    np.testing.assert_array_equal(sample(clone), second)
    rng.set_state(saved)
    np.testing.assert_array_equal(sample(rng), second)
    rng.set_state(initial)
    np.testing.assert_array_equal(sample(rng), first)
    rng.manual_seed(1729)
    np.testing.assert_array_equal(sample(rng), first)

    with ms.DeviceCtx("CPU", 0):
        original = ms.get_rng_state()
        try:
            ms.default_generator.manual_seed(1729)
            np.testing.assert_array_equal(sample(), first)
            np.testing.assert_array_equal(sample(), second)
        finally:
            ms.set_rng_state(original)


class _Rows(torch.autograd.Function):
    """Collect a CPU gradient just as a host-resident table would."""

    @staticmethod
    def forward(ctx, weight, ids, gradients):
        """Select only the rows needed by the accelerator."""
        ctx.gradients = gradients
        return weight.index_select(0, ids)

    @staticmethod
    def backward(ctx, grad):
        """Record the incoming gradient before any conversion."""
        ctx.gradients.append(grad)
        return None, None, None


@pytest.mark.skipif(not os.getenv("MS_OP_PLUGIN_PATH"), reason="Requires the CPU op_plugin")
@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("copy", [False, True])
def test_cpu_rows_to_npu_backward(dtype, copy):
    """
    Feature: Device-aware backward for Tensor.to.
    Description: Copy selected CPU rows to Ascend and differentiate a sum of squares.
    Expectation: The CPU callback receives one gradient in the original dtype and placement.
    """
    gradients = []
    weight = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], dtype=torch.float32, device="cpu", requires_grad=True)
    ids = torch.tensor([0, 2], dtype=torch.int64, device="npu")
    rows = _Rows.apply(weight, ids.to("cpu"), gradients).to(dtype)
    result = rows.to(device=ids.device, copy=True) if copy else rows.to(ids.device)
    assert result.device.type == "npu"
    result.float().square().sum().backward()
    assert len(gradients) == 1
    grad = gradients[0]
    assert grad.device.type == "cpu"
    assert grad.dtype == weight.dtype
    np.testing.assert_array_equal(grad.numpy(), [[2., 4.], [10., 12.]])
    with torch.no_grad():
        assert not rows.to(ids.device).requires_grad
    assert not rows.to(device=ids.device, dtype=torch.int32).requires_grad
