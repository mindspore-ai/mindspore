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
"""Check functional differentiation inside and outside a custom forward."""
import os

import numpy as np
import pytest
import mindspore as ms
from mindspore import msadapter as msa
import torch  # pylint: disable=wrong-import-order  # Activate the Adapter proxy first.
from tests.mark_utils import arg_mark


class _ChunkLoss(torch.autograd.Function):
    """Precompute loss gradients in forward for use in a custom backward pass."""

    @staticmethod
    def forward(ctx, hidden, weight):
        """Save both input gradients and return the scalar loss."""
        def loss(x, w, scale):
            return (x * w).sum() * scale

        transform = torch.func.grad_and_value(loss, argnums=(0, 1))
        (dx, dw), value = transform(hidden, weight, 2)
        assert not torch.is_grad_enabled()
        assert not any(t.requires_grad for t in (dx, dw, value))
        ctx.save_for_backward(dx, dw)
        return value

    @staticmethod
    def backward(ctx, upstream):
        """Scale both saved gradients by the incoming gradient."""
        dx, dw = ctx.saved_tensors
        return dx * upstream, dw * upstream


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_grad_and_value_custom_forward():
    """
    Feature: Functional gradients inside autograd.Function.
    Description: Precompute two gradients in forward and scale them in backward.
    Expectation: Gradients precede the scalar loss and the outer graph remains usable.
    """
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device_id)
    x = msa.tensor([2., 3.]).to(f"npu:{device_id}").requires_grad_()
    w = msa.tensor([4., 5.]).to(f"npu:{device_id}").requires_grad_()
    value = _ChunkLoss.apply(x, w)
    assert value.item() == 46
    assert x.grad is None and w.grad is None
    (value * 3).backward()
    np.testing.assert_array_equal(x.grad.asnumpy(), [24., 30.])
    np.testing.assert_array_equal(w.grad.asnumpy(), [12., 18.])


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_grad_and_value_aux():
    """
    Feature: Single-input grad_and_value with auxiliary outputs.
    Description: Reuse the same transform with and without gradient recording.
    Expectation: Only the scalar contributes to gradients and caller state is unchanged.
    """
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device_id)
    x = msa.tensor([2., 3.]).to(f"npu:{device_id}")
    transform = torch.func.grad_and_value(lambda t: ((t * t).sum(), t + 1), has_aux=True)
    for enabled in (True, False):
        with torch.set_grad_enabled(enabled):
            grad, (value, aux) = transform(x)
            assert torch.is_grad_enabled() == enabled
            assert not x.requires_grad
            assert value.item() == 13
            np.testing.assert_array_equal(grad.asnumpy(), [4., 6.])
            np.testing.assert_array_equal(aux.asnumpy(), [3., 4.])


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_grad_and_value_higher_order():
    """
    Feature: Differentiate the gradient returned by grad_and_value.
    Description: Pass a repeated argument and a nested unused input.
    Expectation: Positions remain independent, unused gradients are zero and second derivatives are recorded.
    """
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device_id)
    x = msa.tensor([2., 3.]).to(f"npu:{device_id}").requires_grad_()
    unused = msa.tensor([7., 8.]).to(f"npu:{device_id}")

    def loss(a, data):
        return (a * a + 3 * data["b"]).sum()

    (dx, other), value = torch.func.grad_and_value(loss, argnums=(0, -1))(x, {"b": x, "unused": unused})
    assert value.item() == 28
    np.testing.assert_array_equal(dx.asnumpy(), [4., 6.])
    np.testing.assert_array_equal(other["b"].asnumpy(), [3., 3.])
    np.testing.assert_array_equal(other["unused"].asnumpy(), [0., 0.])
    second, = torch.autograd.grad(dx.sum(), x)
    np.testing.assert_array_equal(second.asnumpy(), [2., 2.])
    assert x.grad is None and not unused.requires_grad


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_grad_and_value_validation():
    """
    Feature: Validate the functional transform contract.
    Description: Check invalid argument positions, non-scalar results and malformed auxiliary outputs.
    Expectation: Errors restore the caller's grad mode and do not mutate the input.
    """
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device_id)
    x = msa.tensor([2., 3.]).to(f"npu:{device_id}")
    with torch.no_grad():
        for positions in ((), (0, 0), (0, -1), 1, -2):
            with pytest.raises(RuntimeError, match="argnums"):
                torch.func.grad_and_value(lambda t: t.sum(), argnums=positions)(x)
        with pytest.raises(RuntimeError, match="scalar Tensor"):
            torch.func.grad_and_value(lambda t: t * t)(x)
        with pytest.raises(RuntimeError, match="aux"):
            torch.func.grad_and_value(lambda t: t.sum(), has_aux=True)(x)
        assert not torch.is_grad_enabled()
        assert not x.requires_grad
