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
"""Autocast state across an MSAdapter custom autograd function on Ascend."""
import os

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("enabled", [True, False])
def test_custom_bwd_restores_forward_autocast(enabled):
    """
    Feature: Custom backward with an explicit NPU device type.
    Description: Run backward outside the forward scope with the opposite autocast setting.
    Expectation: Backward uses the forward state, computes the gradient and restores the caller's state.
    """
    class Square(msa.autograd.Function):
        """Save the input for the derivative of its square."""

        @staticmethod
        @msa.amp.custom_fwd(device_type="npu")
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x * x

        @staticmethod
        @msa.amp.custom_bwd(device_type="npu")
        def backward(ctx, grad):
            assert msa.is_autocast_enabled("npu") == enabled
            assert msa.get_autocast_dtype("npu") == msa.bfloat16
            (x,) = ctx.saved_tensors
            return grad * (x + x)

    device_id = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device_id)
    value = msa.tensor([1., 2.], device=f"npu:{device_id}").requires_grad_()
    with msa.autocast("npu", enabled=enabled, dtype=msa.bfloat16):
        output = Square.apply(value)
    with msa.autocast("npu", enabled=not enabled, dtype=msa.float16):
        output.sum().backward()
        assert msa.is_autocast_enabled("npu") != enabled
        assert msa.get_autocast_dtype("npu") == msa.float16
    np.testing.assert_array_equal(value.grad.asnumpy(), [2., 4.])
