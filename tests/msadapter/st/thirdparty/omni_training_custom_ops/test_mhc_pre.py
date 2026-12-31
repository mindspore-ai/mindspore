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
"""Ascend and Meta coverage of the Omni mHC input stage."""

import importlib

import numpy as np
import pytest

from tests.mark_utils import arg_mark


def _entry():
    import msadapter as torch

    importlib.import_module("omni_training_custom_ops")
    return torch.ops.custom.npu_manifold_constrained_hyper_connection_pre


def _inputs(prefix, device, training=False):
    import msadapter as torch

    def full(shape, value, dtype=torch.float32):
        if device == "meta":
            return torch.empty(shape, dtype=dtype, device=device)
        return torch.full(shape, value, dtype=dtype, device=device, requires_grad=training)

    return (
        full((*prefix, 4, 512), 1, torch.bfloat16),
        full((24, 2048), 1 / 2048),
        full((3,), 1),
        full((24,), -1),
    )


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=256.0)
@pytest.mark.parametrize("flag", [0, 1])
def test_mhc_pre_meta(flag):
    """
    Feature: Omni mHC pre Meta registration.
    Description: Inspect the tuple in inference and training modes without running the vendor kernel.
    Expectation: Only the final three Meta tensors are empty in inference mode.
    """
    import msadapter as torch

    op = _entry()
    assert op is op.default
    args = _inputs((2, 16), "meta")
    results = op.default(*args, out_flag=flag)
    saved = [(2, 16), (2, 16, 24), (2, 16, 4)] if flag else [(0,)] * 3
    assert [tuple(t.shape) for t in results] == [(2, 16, 512), (2, 16, 4), (2, 16, 4, 4)] + saved
    assert [t.dtype for t in results] == [torch.bfloat16] + [torch.float32] * 5
    assert all(t.device.type == "meta" for t in results)
    with pytest.raises(TypeError):
        op(*args, None)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=512.0)
@pytest.mark.parametrize("prefix,training", [((4,), False), ((1, 1024), True)])
def test_mhc_pre_device(prefix, training):
    """
    Feature: Omni mHC pre and its first-order gradients.
    Description: Project uniform inputs with and without gamma, then differentiate the training results.
    Expectation: Values match the analytic projection and autograd agrees with the explicit device gradient.
    """
    import msadapter as torch

    op = _entry()
    args = _inputs(prefix, "npu", training)
    gamma = torch.full((4, 512), 2.0, dtype=torch.float32, device="npu", requires_grad=True) if training else None
    outputs = op(*args, gamma=gamma, out_flag=1) if training else op(*args)
    assert len(outputs) == 6
    assert [t.dtype for t in outputs] == [torch.bfloat16] + [torch.float32] * 5
    assert [tuple(t.shape) for t in outputs] == [
        (*prefix, 512), (*prefix, 4), (*prefix, 4, 4), prefix, (*prefix, 24), (*prefix, 4)
    ]
    inv = 1 / np.sqrt(1 + 1e-6)
    projection = 2 if training else 1
    logits = projection * inv - 1
    gate = 1 / (1 + np.exp(-logits))
    expected = (4 * (gate + 1e-6), 2 * gate, logits, inv, projection, gate + 1e-6)
    for index, result in enumerate(outputs if training else outputs[:3]):
        rtol = 2 ** -7 if index == 0 else 1e-3
        np.testing.assert_allclose(result.detach().float().asnumpy(), expected[index], rtol=rtol, atol=1e-6)
    if training:
        seeds = tuple(torch.ones_like(t) for t in outputs[:3])
        actual = torch.autograd.grad(outputs[:3], (*args, gamma), grad_outputs=seeds)
        reference = torch.ops.custom.npu_manifold_constrained_hyper_connection_pre_grad(
            *args[:3], *seeds, outputs[3], outputs[4], outputs[5], outputs[1], gamma=gamma
        )
        assert len(actual) == len(reference) == 5
        for grad, direct in zip(actual, reference):
            assert grad.dtype == direct.dtype
            np.testing.assert_allclose(grad.float().asnumpy(), direct.float().asnumpy(), rtol=1e-3, atol=1e-6)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=512.0)
def test_mhc_pre_first_output_grad_without_gamma():
    """
    Feature: Omni pre backward with no gamma and only the layer input participating in the loss.
    Description: Differentiate the first output alone with a uniform upstream gradient.
    Expectation: The post and residual groups contribute no gradients to the four forward inputs.
    """
    import msadapter as torch

    tokens, n, d = 1024, 4, 512
    args = _inputs((tokens,), "npu", training=True)
    h_in = _entry()(*args, out_flag=1)[0]
    grads = torch.autograd.grad(h_in, args, grad_outputs=torch.ones_like(h_in))
    # For an all-ones input each projection is 1 and every pre logit is inv_rms - 1.
    inv = 1 / np.sqrt(1 + 1e-6)
    gate = 1 / (1 + np.exp(1 - inv))
    per_row = d * gate * (1 - gate)
    rows = np.zeros(n * (n + 2))
    rows[:n] = tokens * per_row
    expected = (
        gate + 1e-6 + per_row * (inv - inv ** 3) / d,
        inv * rows[:, None],
        np.array([n * tokens * per_row * inv, 0, 0]),
        rows,
    )
    assert len(grads) == 4
    for grad, arg, value in zip(grads, args, expected):
        assert grad.shape == arg.shape
        assert grad.dtype == arg.dtype
        np.testing.assert_allclose(grad.float().asnumpy(), np.broadcast_to(value, tuple(arg.shape)),
                                   rtol=1e-3, atol=1e-6)
