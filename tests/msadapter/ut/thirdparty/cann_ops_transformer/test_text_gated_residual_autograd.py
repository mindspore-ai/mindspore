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
"""Check TextGatedResidual autograd dispatch without a native CANN installation."""
from importlib import import_module
from unittest.mock import patch

import numpy as np

from mindspore import msadapter as torch
from tests.mark_utils import arg_mark


def _case(with_gate=True, with_gamma=False):
    x = torch.ones((2, 4, 1024), dtype=torch.float16)
    w_down = torch.ones((64, 1024), dtype=torch.float16)
    w_up = torch.ones((1024, 64), dtype=torch.float16)
    w_gate = torch.ones((4, 1024), dtype=torch.float16) if with_gate else None
    gamma = torch.ones((1024,), dtype=torch.float32) if with_gamma else None
    return x, w_down, w_up, w_gate, gamma


def _native_outputs(x, w_down, w_up, w_gate, with_gamma):
    """Build fake native forward outputs and gradients matching one case's shapes."""
    mixed = torch.zeros((x.shape[0], x.shape[1], x.shape[2] // 4), dtype=x.dtype)
    empty = torch.zeros((0,), dtype=x.dtype)
    inject = torch.zeros((x.shape[0], x.shape[1], 4), dtype=x.dtype) if w_gate is not None else empty
    inv_rms = torch.zeros((x.shape[0], x.shape[1], 4), dtype=torch.float32)
    down_pre_act = torch.zeros((x.shape[0], x.shape[1], w_down.shape[0]), dtype=x.dtype)
    up_pre_act = torch.zeros_like(x)
    grads = (torch.zeros_like(x), torch.zeros_like(w_down), torch.zeros_like(w_up),
             torch.zeros_like(w_gate) if w_gate is not None else torch.zeros((0,), dtype=x.dtype),
             torch.zeros((1024,), dtype=torch.float32) if with_gamma else torch.zeros((0,), dtype=torch.float32))
    return (mixed, inject, inv_rms, down_pre_act, up_pre_act), grads


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_text_gated_residual_backward_dispatch():
    """
    Feature: Autograd for TextGatedResidual with optional w_gate and gamma.
    Description: Simulate the five native forward outputs and five backward gradients.
    Expectation: Propagate gradients in the correct public slots and pass None for absent inputs.
    """
    post = import_module("cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual")
    x, w_down, w_up, w_gate, gamma = _case(with_gate=True, with_gamma=True)
    forward_outputs, grads = _native_outputs(x, w_down, w_up, w_gate, True)
    with patch.object(post, "_extension") as extension:
        native = extension.return_value
        native.text_gated_residual.return_value = forward_outputs
        native.text_gated_residual_backward.return_value = grads
        for tensor in (x, w_down, w_up, w_gate, gamma):
            tensor.requires_grad_(True)
        mixed, inject = post.text_gated_residual(x, w_down, w_up, w_gate, 4, gamma, 1e-6)
        (mixed.sum() + inject.sum()).backward()
        assert native.text_gated_residual.call_count == 1
        assert native.text_gated_residual.call_args.args[7] is True
        native.text_gated_residual_backward.assert_called_once()
        bwd_args = native.text_gated_residual_backward.call_args.args
        assert tuple(bwd_args[0].shape) == (2, 4, 256)  # grad_mixed
        assert tuple(bwd_args[1].shape) == (2, 4, 4)  # grad_inject
        assert bwd_args[7].dtype == torch.float32 and tuple(bwd_args[7].shape) == (2, 4, 4)  # inv_rms
        assert tuple(bwd_args[8].shape) == (2, 4, 4)  # inject
        assert tuple(bwd_args[9].shape) == (2, 4, 64)  # down_pre_act
        assert tuple(bwd_args[10].shape) == tuple(x.shape)  # up_pre_act
        assert bwd_args[11] == 4
        for tensor, expected in zip((x, w_down, w_up, w_gate, gamma), grads):
            np.testing.assert_array_equal(tensor.grad.asnumpy(), expected.asnumpy())


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_text_gated_residual_partial_needs_input_grad():
    """
    Feature: Partial gradient demand through the custom Function.
    Description: Enable grad only on x while the native backward returns all five gradients.
    Expectation: Only x receives a gradient; frozen inputs and non-tensor arguments receive None.
    """
    post = import_module("cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual")
    x, w_down, w_up, w_gate, gamma = _case(with_gate=True, with_gamma=True)
    forward_outputs, grads = _native_outputs(x, w_down, w_up, w_gate, True)
    with patch.object(post, "_extension") as extension:
        native = extension.return_value
        native.text_gated_residual.return_value = forward_outputs
        native.text_gated_residual_backward.return_value = grads
        x.requires_grad_(True)
        mixed, inject = post.text_gated_residual(x, w_down, w_up, w_gate, 4, gamma, 1e-6)
        (mixed.sum() + inject.sum()).backward()
        assert x.grad is not None
        for tensor in (w_down, w_up, w_gate, gamma):
            assert tensor.grad is None


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_text_gated_residual_inference():
    """
    Feature: Direct TextGatedResidual inference.
    Description: Call the operator with frozen inputs and then with gradient recording disabled.
    Expectation: Both paths bypass the custom autograd function and return mixed only when w_gate is None.
    """
    post = import_module("cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual")
    x, w_down, w_up, w_gate, gamma = _case(with_gate=False)
    forward_outputs, _ = _native_outputs(x, w_down, w_up, w_gate, False)
    with patch.object(post, "_extension") as extension, patch.object(post, "_TextGatedResidualFunction") as function:
        native = extension.return_value
        native.text_gated_residual.return_value = forward_outputs
        result = post.text_gated_residual(x, w_down, w_up, w_gate, 4, gamma, 1e-6)
        assert not isinstance(result, tuple)
        assert not result.requires_grad
        x.requires_grad_(True)
        with torch.no_grad():
            assert not post.text_gated_residual(x, w_down, w_up, w_gate, 4, gamma, 1e-6).requires_grad
        assert native.text_gated_residual.call_count == 2
        assert native.text_gated_residual.call_args.args[7] is False
        function.apply.assert_not_called()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_text_gated_residual_single_output_backward():
    """
    Feature: Single-output gradient dispatch with materialize_grads disabled.
    Description: Backpropagate from inject alone (grad_mixed=None) and from mixed alone (grad_inject=None).
    Expectation: The missing output slot is zero-filled into the native backward call at the correct argument index.
    """
    post = import_module("cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual")
    for inject_only in (True, False):
        x, w_down, w_up, w_gate, gamma = _case(with_gate=True, with_gamma=False)
        forward_outputs, grads = _native_outputs(x, w_down, w_up, w_gate, False)
        with patch.object(post, "_extension") as extension:
            native = extension.return_value
            native.text_gated_residual.return_value = forward_outputs
            native.text_gated_residual_backward.return_value = grads
            x.requires_grad_(True)
            w_gate.requires_grad_(True)
            mixed, inject = post.text_gated_residual(x, w_down, w_up, w_gate, 4, gamma, 1e-6)
            (inject.sum() if inject_only else mixed.sum()).backward()
            bwd_args = native.text_gated_residual_backward.call_args.args
            assert tuple(bwd_args[0].shape) == (2, 4, 256)  # grad_mixed
            assert tuple(bwd_args[1].shape) == (2, 4, 4)  # grad_inject
            zeros_slot = bwd_args[0] if inject_only else bwd_args[1]
            assert np.count_nonzero(zeros_slot.asnumpy()) == 0
            assert x.grad is not None and w_gate.grad is not None
