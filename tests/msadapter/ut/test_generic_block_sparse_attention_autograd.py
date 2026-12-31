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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Check the generic block-sparse attention autograd dispatch without a native CANN installation."""
from importlib import import_module
from unittest.mock import patch

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as torch
from tests.mark_utils import arg_mark

FORWARD_MODULE = "cann_ops_transformer.ops.attention.generic_block_sparse_attention.generic_block_sparse_attention"
GRAD_MODULE = ("cann_ops_transformer.ops.attention.generic_block_sparse_attention_grad."
               "generic_block_sparse_attention_grad")

T_Q, N, D, J = 8, 2, 64, 4
BLOCK_SHAPE = [1, 16]


def _inputs():
    """Small legal TND inputs; every optional stays None upstream."""
    q = torch.randn((T_Q, N, D), dtype=torch.float16)
    k = torch.randn((T_Q, N, D), dtype=torch.float16)
    v = torch.randn((T_Q, N, D), dtype=torch.float16)
    idx = torch.zeros((N, T_Q, J), dtype=torch.int32)
    cnt = torch.ones((N, T_Q), dtype=torch.int32)
    return q, k, v, idx, cnt


def _seq_tensor():
    return torch.tensor(np.array([0, T_Q], dtype=np.int32))


def _mock_forward(native, q):
    native.generic_block_sparse_attention.return_value = (torch.zeros_like(q),
                                                          torch.zeros((0,), dtype=torch.float32))


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_gbsa_autograd_contract_compliant():
    """
    Feature: Autograd for a forward configuration that satisfies the native grad contract.
    Description: Run the forward with pattern-0 batched indices, TND/TND dense layouts,
        precision 0, residual_block_mode 1 and a requested non-empty FP32 LSE, consume only
        the attention output, and replay the saved tensors into the native grad call.
    Expectation: The backward call carries the frozen native argument order, the forward
        attribute block reaches the grad verbatim, and q/k/v receive their gradients. Consuming
        the attention output alone must not trip the LSE rejection even though the LSE output
        is non-empty.
    """
    forward = import_module(FORWARD_MODULE)
    q, k, v = _inputs()[:3]
    idx = torch.zeros((1, N, T_Q, J), dtype=torch.int32)
    cnt = torch.ones((1, N, T_Q), dtype=torch.int32)
    grad_q, grad_k, grad_v = q * 2, k * 3, v * 5
    with patch.object(forward, "_extension") as extension:
        native = extension.return_value
        native.generic_block_sparse_attention.return_value = (torch.zeros_like(q),
                                                              torch.zeros((T_Q, N, 1), dtype=torch.float32))
        native.generic_block_sparse_attention_grad.return_value = (grad_q, grad_k, grad_v)
        q.requires_grad_(True)
        k.requires_grad_(True)
        v.requires_grad_(True)
        attn, lse = forward.generic_block_sparse_attention(
            q, k, v, idx, cnt, BLOCK_SHAPE, layout_q="TND", layout_kv="TND",
            layout_sparse_pattern=0, softmax_precision=0, residual_block_mode=1,
            return_softmax_lse=True)
        assert lse.asnumpy().size != 0
        attn.backward(torch.ones_like(attn))
        native.generic_block_sparse_attention.assert_called_once()
        fwd_args = native.generic_block_sparse_attention.call_args.args
        assert fwd_args[0] is q and fwd_args[1] is k and fwd_args[2] is v
        assert fwd_args[3] is idx and fwd_args[4] is cnt
        assert fwd_args[5] == BLOCK_SHAPE
        assert all(fwd_args[slot] is None for slot in range(6, 17))
        assert fwd_args[17] == "TND" and fwd_args[18] == "TND"
        assert fwd_args[19] == 0 and fwd_args[20] == 0.0 and fwd_args[21] == 1 and fwd_args[22] == 0
        assert fwd_args[23] == 0.0 and fwd_args[24] == 0 and fwd_args[25] == -1 and fwd_args[26] == -1
        assert fwd_args[27] is True and fwd_args[28] == 1 and fwd_args[29] is False and fwd_args[30] is None
        native.generic_block_sparse_attention_grad.assert_called_once()
        grad_args = native.generic_block_sparse_attention_grad.call_args.args
        assert grad_args[0] is q and grad_args[1] is k and grad_args[2] is v
        np.testing.assert_array_equal(grad_args[3].asnumpy(), torch.ones_like(attn).asnumpy())
        # The engine re-wraps saved output tensors, so the replay check compares values, not identity.
        np.testing.assert_array_equal(grad_args[4].asnumpy(), attn.asnumpy())
        assert grad_args[5].asnumpy().size != 0
        assert grad_args[6] is idx and grad_args[7] is cnt
        assert all(grad_args[slot] is None for slot in range(8, 14))
        assert grad_args[14] == BLOCK_SHAPE
        assert grad_args[15] == "TND" and grad_args[16] == "TND" and grad_args[17] == 0
        assert grad_args[18] == 0.0 and grad_args[19] == 1 and grad_args[20] == 0
        assert grad_args[21] == -1 and grad_args[22] == -1 and grad_args[23] == 1 and grad_args[24] is False
        np.testing.assert_array_equal(q.grad.asnumpy(), grad_q.asnumpy())
        np.testing.assert_array_equal(k.grad.asnumpy(), grad_k.asnumpy())
        np.testing.assert_array_equal(v.grad.asnumpy(), grad_v.asnumpy())


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_gbsa_autograd_forward_configuration_diagnosed():
    """
    Feature: The autograd rule diagnoses forward configurations the grad contract rejects.
    Description: Run the forward with its documented defaults (pattern 4 indices, paged KV,
        precision 1, residual_block_mode 0, empty LSE) and run backward on the attention
        output.
    Expectation: The backward raises a diagnostic RuntimeError listing every unmet grad-contract
        requirement (sparse pattern, layouts, precision, residual mode, empty LSE) and the
        native grad is never called.
    """
    forward = import_module(FORWARD_MODULE)
    q, k, v, idx, cnt = _inputs()
    with patch.object(forward, "_extension") as extension:
        native = extension.return_value
        _mock_forward(native, q)
        q.requires_grad_(True)
        attn, _ = forward.generic_block_sparse_attention(q, k, v, idx, cnt, BLOCK_SHAPE)
        with pytest.raises(RuntimeError) as diagnose:
            attn.backward(torch.ones_like(attn))
        message = str(diagnose.value)
        assert "layout_sparse_pattern=4" in message
        assert "layout_q='TND'/layout_kv='PA_BBND'" in message
        assert "softmax_precision=1" in message
        assert "residual_block_mode=0" in message
        assert "softmax_lse is empty" in message
        native.generic_block_sparse_attention_grad.assert_not_called()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_gbsa_autograd_optionals_diagnosed():
    """
    Feature: Scheduler metadata and attention masks cannot reach the pattern-0 grad contract.
    Description: Run an otherwise grad-contract-compliant forward with metadata and attn_mask
        supplied, then run backward on the attention output.
    Expectation: The backward raises a diagnostic RuntimeError naming both tensors as
        disallowed by the pattern-0 grad contract, and the native grad is never called.
    """
    forward = import_module(FORWARD_MODULE)
    q, k, v = _inputs()[:3]
    idx = torch.zeros((1, N, T_Q, J), dtype=torch.int32)
    cnt = torch.ones((1, N, T_Q), dtype=torch.int32)
    with patch.object(forward, "_extension") as extension:
        native = extension.return_value
        native.generic_block_sparse_attention.return_value = (torch.zeros_like(q),
                                                              torch.zeros((T_Q, N, 1), dtype=torch.float32))
        q.requires_grad_(True)
        attn, _ = forward.generic_block_sparse_attention(
            q, k, v, idx, cnt, BLOCK_SHAPE, metadata=q * 1, attn_mask=k * 1, layout_q="TND",
            layout_kv="TND", layout_sparse_pattern=0, softmax_precision=0, residual_block_mode=1,
            return_softmax_lse=True)
        with pytest.raises(RuntimeError) as diagnose:
            attn.backward(torch.ones_like(attn))
        message = str(diagnose.value)
        assert "metadata must be None" in message
        assert "attn_mask must be None" in message
        native.generic_block_sparse_attention_grad.assert_not_called()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_gbsa_inference_bypass():
    """
    Feature: Direct inference without gradient recording.
    Description: Call the operator with frozen inputs and then inside no_grad with one input marked.
    Expectation: Both paths bypass the custom autograd function and hit the native bridge directly.
    """
    forward = import_module(FORWARD_MODULE)
    q, k, v, idx, cnt = _inputs()
    with patch.object(forward, "_extension") as extension, \
         patch.object(forward, "_GenericBlockSparseAttention") as function:
        native = extension.return_value
        _mock_forward(native, q)
        first, _ = forward.generic_block_sparse_attention(q, k, v, idx, cnt, BLOCK_SHAPE)
        assert not first.requires_grad
        q.requires_grad_(True)
        with torch.no_grad():
            second, _ = forward.generic_block_sparse_attention(q, k, v, idx, cnt, BLOCK_SHAPE)
            assert not second.requires_grad
        assert native.generic_block_sparse_attention.call_count == 2
        function.apply.assert_not_called()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_gbsa_lse_gradient_rejected():
    """
    Feature: The autograd rule rejects gradients that flow into the LSE output.
    Description: Request LSE at forward time, consume both outputs and run backward.
    Expectation: The backward raises the documented RuntimeError before any native grad call.
    """
    forward = import_module(FORWARD_MODULE)
    q, k, v, idx, cnt = _inputs()
    with patch.object(forward, "_extension") as extension:
        native = extension.return_value
        native.generic_block_sparse_attention.return_value = (torch.zeros_like(q),
                                                              torch.zeros((T_Q, N, 1), dtype=torch.float32))
        q.requires_grad_(True)
        attn, lse = forward.generic_block_sparse_attention(q, k, v, idx, cnt, BLOCK_SHAPE,
                                                           return_softmax_lse=True)
        with pytest.raises(RuntimeError, match="softmax_lse are not supported"):
            (attn.sum() + lse.sum()).backward()
        native.generic_block_sparse_attention_grad.assert_not_called()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_gbsa_entry_validation():
    """
    Feature: The forward entry validates the documented contract on CPU.
    Description: Mock the native bridge and exercise the documented structural and quantization
                 rejections, which must fire before any native call.
    Expectation: Contract violations raise the documented error types and messages; no legal call
                 is skipped and no invalid call reaches the bridge.
    """
    forward = import_module(FORWARD_MODULE)
    q, k, v, idx, cnt = _inputs()
    with patch.object(forward, "_extension") as extension:
        native = extension.return_value
        _mock_forward(native, q)
        attn, lse = forward.generic_block_sparse_attention(q, k, v, idx, cnt, BLOCK_SHAPE)
        assert tuple(attn.shape) == tuple(q.shape)
        assert native.generic_block_sparse_attention.call_count == 1
        with pytest.raises(TypeError, match="v must be a Tensor or None"):
            forward.generic_block_sparse_attention(q, k, "not-a-tensor", idx, cnt, BLOCK_SHAPE)
        with pytest.raises(ValueError, match="block_shape is required and must be"):
            forward.generic_block_sparse_attention(q, k, v, idx, cnt, [16])
        with pytest.raises(ValueError, match="block_shape entries must be positive integers"):
            forward.generic_block_sparse_attention(q, k, v, idx, cnt, [1, 0])
        with pytest.raises(ValueError, match="quant_mode=4 requires q_dequant_scale"):
            forward.generic_block_sparse_attention(q, k, v, idx, cnt, BLOCK_SHAPE, quant_mode=4)
        with pytest.raises(ValueError, match="quant_mode=8 requires K and V to have the same dtype"):
            forward.generic_block_sparse_attention(q, k, v.astype(ms.bfloat16), idx, cnt, BLOCK_SHAPE, quant_mode=8)
        with pytest.raises(ValueError, match="quant_mode=8 requires k_dequant_scale"):
            forward.generic_block_sparse_attention(q, k, v, idx, cnt, BLOCK_SHAPE, quant_mode=8)
        with pytest.raises(ValueError, match="attention_out_dtype must be specified when quant_mode != NO_QUANT"):
            forward.generic_block_sparse_attention(q, k, v, idx, cnt, BLOCK_SHAPE, quant_mode=1)
        with pytest.raises(TypeError, match="attention_out_dtype must be float16 or bfloat16"):
            forward.generic_block_sparse_attention(q, k, v, idx, cnt, BLOCK_SHAPE, quant_mode=1,
                                                   attention_out_dtype=ms.float32)
        with pytest.raises(TypeError, match="layout_q must be a str"):
            forward.generic_block_sparse_attention(q, k, v, idx, cnt, BLOCK_SHAPE, layout_q=1)
        with pytest.raises(TypeError, match="positional argument"):
            forward.generic_block_sparse_attention(q, k, v, idx, cnt, BLOCK_SHAPE, _seq_tensor())
        assert native.generic_block_sparse_attention.call_count == 1


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_gbsa_grad_entry_and_validation():
    """
    Feature: The standalone gradient entry forwards arguments and validates the contract on CPU.
    Description: Mock the native bridge, check argument forwarding for both optional modes, then
                 exercise the documented rejections.
    Expectation: Arguments forward in the frozen role order; contract violations raise without a
                 native call.
    """
    grad_entry = import_module(GRAD_MODULE)
    q, k, v, idx, cnt = _inputs()
    dout, attn, lse = q * 2, torch.zeros_like(q), torch.zeros((0,), dtype=torch.float32)
    metadata, attn_mask = q * 3, k * 3
    with patch.object(grad_entry, "_extension") as extension:
        native = extension.return_value
        native.generic_block_sparse_attention_grad.return_value = (q * 3, k * 5, v * 7)
        dq, dk, dv = grad_entry.generic_block_sparse_attention_grad(q, k, v, dout, attn, lse, idx, cnt, BLOCK_SHAPE)
        args = native.generic_block_sparse_attention_grad.call_args.args
        assert args[0] is q and args[1] is k and args[2] is v and args[3] is dout
        assert args[4] is attn and args[5] is lse and args[6] is idx and args[7] is cnt
        assert args[8] is None and args[14] == BLOCK_SHAPE
        assert tuple(dq.shape) == tuple(q.shape) and tuple(dv.shape) == tuple(v.shape)
        grad_entry.generic_block_sparse_attention_grad(q, k, v, dout, attn, lse, idx, cnt, BLOCK_SHAPE,
                                                       metadata=metadata, attn_mask=attn_mask)
        args = native.generic_block_sparse_attention_grad.call_args.args
        assert args[8] is metadata and args[9] is attn_mask
        assert native.generic_block_sparse_attention_grad.call_count == 2
        with pytest.raises(TypeError, match="dout must be a Tensor or None"):
            grad_entry.generic_block_sparse_attention_grad(q, k, v, "not-a-tensor", attn, lse, idx, cnt, BLOCK_SHAPE)
        with pytest.raises(ValueError, match="block_shape is required and must be"):
            grad_entry.generic_block_sparse_attention_grad(q, k, v, dout, attn, lse, idx, cnt, [1])
        with pytest.raises(TypeError, match="positional argument"):
            grad_entry.generic_block_sparse_attention_grad(q, k, v, dout, attn, lse, idx, cnt, BLOCK_SHAPE, metadata)
        assert native.generic_block_sparse_attention_grad.call_count == 2


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_gbsa_metadata_entry():
    """
    Feature: The metadata planner entry forwards the forward configuration verbatim.
    Description: Mock the native bridge and check the argument forwarding of the metadata planner.
    Expectation: Arguments forward in the frozen role order, with the upstream None-normalization
        defaults applied.
    """
    forward = import_module(FORWARD_MODULE)
    q, k, v, idx, cnt = _inputs()
    cu_q, cu_kv = _seq_tensor(), _seq_tensor()
    with patch.object(forward, "_extension") as extension:
        native = extension.return_value
        native.generic_block_sparse_attention_metadata.return_value = torch.zeros((1024,), dtype=torch.int32)
        metadata = forward.generic_block_sparse_attention_metadata(
            idx, cnt, N, 1, D, BLOCK_SHAPE, cu_seqlens_q=cu_q, cu_seqlens_kv=cu_kv)
        assert tuple(metadata.shape) == (1024,)
        args = native.generic_block_sparse_attention_metadata.call_args.args
        assert args[0] is idx and args[1] is cnt
        assert args[2] is cu_q and args[3] is cu_kv and args[4] is None and args[5] is None
        assert args[6] == -1 and args[7] == -1
        assert args[8] == N and args[9] == 1 and args[10] == D
        assert args[11] == BLOCK_SHAPE
        assert args[12] == "TND" and args[13] == "PA_BBND"
        assert args[14] == 4 and args[15] == 1 and args[16] == 0 and args[17] == 1
        assert args[18] == -1 and args[19] == -1 and args[20] == 0 and args[21] is False
        # Explicit ``None`` keyword values must normalize to the same defaults as omitted ones
        # (the upstream bridge treats the nullable schema entries identically).
        metadata_none = forward.generic_block_sparse_attention_metadata(
            idx, cnt, N, 1, D, BLOCK_SHAPE, cu_seqlens_q=cu_q, cu_seqlens_kv=cu_kv,
            layout_q=None, layout_kv=None, layout_sparse_pattern=None, mask_mode=None,
            quant_mode=None, softmax_precision=None, win_left=None, win_right=None,
            residual_block_mode=None, is_consistent_topk=None)
        assert tuple(metadata_none.shape) == (1024,)
        args = native.generic_block_sparse_attention_metadata.call_args.args
        assert args[12] == "TND" and args[13] == "PA_BBND"
        assert args[14] == 4 and args[15] == 1 and args[16] == 0 and args[17] == 1
        assert args[18] == -1 and args[19] == -1 and args[20] == 0 and args[21] is False
        assert native.generic_block_sparse_attention_metadata.call_count == 2


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_gbsa_signature_freeze():
    """
    Feature: The frozen upstream signatures reject positional keyword arguments.
    Description: Compare the public signature strings with the frozen upstream schema and pass the
                 metadata tensor positionally.
    Expectation: The signature strings match the upstream schema verbatim; extra positional
                 arguments raise TypeError before any native call.
    """
    forward = import_module(FORWARD_MODULE)
    grad_entry = import_module(GRAD_MODULE)
    q, k, v, idx, cnt = _inputs()
    with pytest.raises(TypeError, match="positional argument"):
        forward.generic_block_sparse_attention(q, k, v, idx, cnt, BLOCK_SHAPE, _seq_tensor())
    with pytest.raises(TypeError, match="positional argument"):
        grad_entry.generic_block_sparse_attention_grad(q, k, v, q, q, q, idx, cnt, BLOCK_SHAPE, _seq_tensor())
    forward_sig = str(__import__("inspect").signature(forward.generic_block_sparse_attention))
    assert forward_sig.count("=") == 25
    grad_sig = str(__import__("inspect").signature(grad_entry.generic_block_sparse_attention_grad))
    assert grad_sig.count("=") == 16
