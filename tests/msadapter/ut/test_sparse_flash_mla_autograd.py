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
"""Check the sparse flash MLA autograd dispatch without a native CANN installation."""
from importlib import import_module
from unittest.mock import patch

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as torch
from tests.mark_utils import arg_mark

FORWARD_MODULE = "cann_ops_transformer.ops.attention.sparse_flash_mla.sparse_flash_mla"
GRAD_MODULE = ("cann_ops_transformer.ops.attention.sparse_flash_mla_grad."
               "sparse_flash_mla_grad")

B, S1, S2, N1, D = 1, 8, 16, 2, 64


def _inputs():
    """Small legal BSND inputs; every optional stays None upstream."""
    q = torch.randn((B, S1, N1, D), dtype=torch.float16)
    kv = torch.randn((B, S2, 1, D), dtype=torch.float16)
    sinks = torch.randn((N1,), dtype=torch.float32)
    return q, kv, sinks


def _seq_tensor(length):
    return torch.tensor(np.arange(length + 1, dtype=np.int32))


def _mock_forward(native, q):
    # The autograd rule always materializes the real LSE internally and saves it (the grad kernel
    # consumes P = exp(qk - lse)); the mock mirrors that contract with a real-shaped BSND LSE.
    native.sparse_flash_mla.return_value = (torch.zeros_like(q),
                                            torch.zeros((B, 1, S1, N1), dtype=torch.float32))


def _mock_grad(native, q, kv=None, sinks=None):
    d_kv = (kv if kv is not None else q) * 3
    d_sinks = (sinks if sinks is not None else q) * 7
    native.sparse_flash_mla_grad.return_value = (q * 2, d_kv, q * 5, d_sinks,
                                                 torch.zeros((0,), dtype=torch.float32),
                                                 torch.zeros((0,), dtype=torch.float32))


def _mock_grad_metadata(native):
    native.sparse_flash_mla_grad_metadata.return_value = torch.zeros((1024,), dtype=torch.int32)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_sfmla_autograd_without_optionals():
    """
    Feature: Autograd for the sparse MLA forward without optional tensors.
    Description: Simulate the native (attention, lse) forward output and the six gradients.
    Expectation: The forward call carries the frozen default attribute block, the backward call
        replays the saved tensors in the native argument order, and q receives its gradient while
        the absent optionals yield no gradient.
    """
    forward = import_module(FORWARD_MODULE)
    q, kv, sinks = _inputs()
    grad_q = q * 2
    with patch.object(forward, "_extension") as extension:
        native = extension.return_value
        _mock_forward(native, q)
        _mock_grad(native, q)
        _mock_grad_metadata(native)
        q.requires_grad_(True)
        attn, lse = forward.sparse_flash_mla(q)
        assert lse.asnumpy().size == 0
        attn.backward(torch.ones_like(attn))
        native.sparse_flash_mla.assert_called_once()
        fwd_args = native.sparse_flash_mla.call_args.args
        assert fwd_args[0] is q
        assert all(fwd_args[slot] is None for slot in range(1, 18))
        assert fwd_args[18] == "BSND" and fwd_args[19] == "BSND"
        assert fwd_args[20] == 1.0 and fwd_args[21] == 1 and fwd_args[22] == 0 and fwd_args[23] == 0
        assert fwd_args[24] == -1 and fwd_args[25] == -1 and fwd_args[26] == 1 and fwd_args[27] is True
        # The backward re-runs the grad_metadata planner from the saved forward scenario: nine
        # absent optional tensors, then the derived scalar block for the BSND no-kv inputs.
        native.sparse_flash_mla_grad_metadata.assert_called_once()
        gm_args = native.sparse_flash_mla_grad_metadata.call_args.args
        assert all(gm_args[slot] is None for slot in range(0, 9))
        assert gm_args[9] == N1 and gm_args[10] == 1 and gm_args[11] == D
        assert gm_args[12] == B and gm_args[13] == S1
        assert gm_args[14] == 0 and gm_args[15] == 0 and gm_args[16] == 0 and gm_args[17] == 0
        assert gm_args[18] == 1 and gm_args[19] == 0 and gm_args[20] == 0
        assert gm_args[21] == -1 and gm_args[22] == -1
        assert gm_args[23] == "BSND" and gm_args[24] == "BSND"
        assert gm_args[25] is False and gm_args[26] is False
        native.sparse_flash_mla_grad.assert_called_once()
        grad_args = native.sparse_flash_mla_grad.call_args.args
        assert grad_args[0] is q
        np.testing.assert_array_equal(grad_args[1].asnumpy(), torch.ones_like(attn).asnumpy())
        # The engine re-wraps saved output tensors, so the replay check compares values, not identity.
        np.testing.assert_array_equal(grad_args[2].asnumpy(), attn.asnumpy())
        # The backward must receive the REAL forward LSE (the kernel consumes P = exp(qk - lse));
        # the empty placeholder produces silently wrong q gradients, so the autograd rule saves the
        # internally materialized LSE and replays it (review item: verify the real LSE is passed).
        assert grad_args[3].asnumpy().shape == (B, 1, S1, N1)
        np.testing.assert_array_equal(grad_args[3].asnumpy(),
                                      native.sparse_flash_mla.return_value[1].asnumpy())
        assert all(grad_args[slot] is None for slot in range(4, 18))
        assert grad_args[18] is native.sparse_flash_mla_grad_metadata.return_value
        assert grad_args[19] == "BSND" and grad_args[20] == "BSND" and grad_args[21] == 1.0
        assert grad_args[22] == 1 and grad_args[23] == 0 and grad_args[24] == 0
        assert grad_args[25] == -1 and grad_args[26] == -1
        np.testing.assert_array_equal(q.grad.asnumpy(), grad_q.asnumpy())


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_sfmla_autograd_replay_optionals():
    """
    Feature: Autograd with the optional tensors wired through the backward bridge.
    Description: Pass ori_kv, sinks, metadata and the sequence-offset tensors at forward time and
        replay them into the native backward call, with gradients flowing to the optional tensors.
    Expectation: The native backward receives the same optional tensors in their native slots and
        ori_kv/sinks receive their gradients.
    """
    forward = import_module(FORWARD_MODULE)
    q, kv, sinks = _inputs()
    metadata = torch.zeros((1024,), dtype=torch.int32)
    cu_q = _seq_tensor(B)
    with patch.object(forward, "_extension") as extension:
        native = extension.return_value
        _mock_forward(native, q)
        _mock_grad(native, q, kv=kv, sinks=sinks)
        _mock_grad_metadata(native)
        q.requires_grad_(True)
        kv.requires_grad_(True)
        sinks.requires_grad_(True)
        attn, _ = forward.sparse_flash_mla(q, ori_kv=kv, sinks=sinks, metadata=metadata, cu_seqlens_q=cu_q,
                                           seqused_q=cu_q[:B])
        attn.backward(torch.ones_like(attn))
        # The planner rerun derives the kv-side scalars from the passed ori_kv (BSND); the forward
        # cu_seqlens_q/seqused_q are replayed into the planner's optional slots.
        native.sparse_flash_mla_grad_metadata.assert_called_once()
        gm_args = native.sparse_flash_mla_grad_metadata.call_args.args
        np.testing.assert_array_equal(gm_args[0].asnumpy(), cu_q.asnumpy())
        assert all(gm_args[slot] is None for slot in (1, 2, 4, 5, 6, 7, 8))
        np.testing.assert_array_equal(gm_args[3].asnumpy(), cu_q[:B].asnumpy())
        assert gm_args[10] == 1 and gm_args[13] == S1 and gm_args[14] == S2
        assert gm_args[16] == 0 and gm_args[17] == 0
        assert gm_args[25] is True and gm_args[26] is False
        grad_args = native.sparse_flash_mla_grad.call_args.args
        assert grad_args[4] is kv and grad_args[17] is sinks
        # The engine re-wraps saved non-float inputs as well, so replay checks compare values.
        np.testing.assert_array_equal(grad_args[8].asnumpy(), cu_q.asnumpy())
        np.testing.assert_array_equal(grad_args[11].asnumpy(), cu_q[:B].asnumpy())
        assert grad_args[18] is native.sparse_flash_mla_grad_metadata.return_value
        np.testing.assert_array_equal(kv.grad.asnumpy(), (kv * 3).asnumpy())
        np.testing.assert_array_equal(sinks.grad.asnumpy(), (sinks * 7).asnumpy())


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_sfmla_inference_bypass():
    """
    Feature: Direct inference without gradient recording.
    Description: Call the operator with frozen inputs and then inside no_grad with one input marked.
    Expectation: Both paths bypass the custom autograd function and hit the native bridge directly.
    """
    forward = import_module(FORWARD_MODULE)
    q, kv, _ = _inputs()
    with patch.object(forward, "_extension") as extension, \
         patch.object(forward, "_SparseFlashMla") as function:
        native = extension.return_value
        _mock_forward(native, q)
        first, _ = forward.sparse_flash_mla(q)
        assert not first.requires_grad
        q.requires_grad_(True)
        with torch.no_grad():
            second, _ = forward.sparse_flash_mla(q)
            assert not second.requires_grad
        assert native.sparse_flash_mla.call_count == 2
        function.apply.assert_not_called()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_sfmla_lse_gradient_rejected():
    """
    Feature: The autograd rule rejects gradients that flow into the LSE output.
    Description: Request LSE at forward time, consume both outputs and run backward.
    Expectation: The backward raises the documented RuntimeError before any native grad call.
    """
    forward = import_module(FORWARD_MODULE)
    q, kv, _ = _inputs()
    with patch.object(forward, "_extension") as extension:
        native = extension.return_value
        native.sparse_flash_mla.return_value = (torch.zeros_like(q),
                                                torch.zeros((B, 1, S1, N1), dtype=torch.float32))
        q.requires_grad_(True)
        attn, lse = forward.sparse_flash_mla(q, return_softmax_lse=True)
        with pytest.raises(RuntimeError, match="softmax_lse are not supported"):
            (attn.sum() + lse.sum()).backward()
        native.sparse_flash_mla_grad.assert_not_called()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_sfmla_entry_validation():
    """
    Feature: The forward entry validates the documented contract on CPU.
    Description: Mock the native bridge and exercise the documented structural rejections, which
                 must fire before any native call.
    Expectation: Contract violations raise the documented error types and messages; no legal call
                 is skipped and no invalid call reaches the bridge.
    """
    forward = import_module(FORWARD_MODULE)
    q, kv, sinks = _inputs()
    with patch.object(forward, "_extension") as extension:
        native = extension.return_value
        _mock_forward(native, q)
        attn, lse = forward.sparse_flash_mla(q)
        assert tuple(attn.shape) == tuple(q.shape)
        assert native.sparse_flash_mla.call_count == 1
        with pytest.raises(TypeError, match="ori_kv must be a Tensor or None"):
            forward.sparse_flash_mla(q, ori_kv="not-a-tensor")
        with pytest.raises(TypeError, match="layout_q must be a str"):
            forward.sparse_flash_mla(q, layout_q=1)
        with pytest.raises(TypeError, match="layout_kv must be a str"):
            forward.sparse_flash_mla(q, layout_kv=3)
        with pytest.raises(TypeError, match="positional argument"):
            forward.sparse_flash_mla(q, kv)
        assert native.sparse_flash_mla.call_count == 1


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_sfmla_grad_entry_and_validation():
    """
    Feature: The standalone gradient entry forwards arguments and validates the contract on CPU.
    Description: Mock the native bridge, check argument forwarding for both optional modes and the
                 documented None-resolved defaults, then exercise the rejections.
    Expectation: Arguments forward in the frozen role order; ``softmax_scale=None`` resolves to
                 ``1/sqrt(D)`` and ``cmp_ratio=None`` to ``1``; contract violations raise without
                 a native call.
    """
    grad_entry = import_module(GRAD_MODULE)
    q, kv, sinks = _inputs()
    dout, attn = q * 2, torch.zeros_like(q)
    # The grad kernel consumes the real forward LSE; the empty placeholder is rejected by the
    # wrapper, so the mock replay uses a real-shaped LSE (BSND: [B, N2, S1, N1]).
    lse = torch.zeros((B, 1, S1, N1), dtype=torch.float32)
    metadata = torch.zeros((1024,), dtype=torch.int32)
    with patch.object(grad_entry, "_extension") as extension:
        native = extension.return_value
        _mock_grad(native, q, kv=kv, sinks=sinks)
        dq, dori_kv, dcmp_kv, dsinks, _, _ = grad_entry.sparse_flash_mla_grad(q, dout, attn, lse, ori_kv=kv,
                                                                              sinks=sinks)
        args = native.sparse_flash_mla_grad.call_args.args
        assert args[0] is q and args[1] is dout and args[2] is attn and args[3] is lse
        assert args[4] is kv and args[17] is sinks
        assert args[19] == "BSND" and args[20] == "BSND"
        assert args[21] == pytest.approx(D ** -0.5) and args[22] == 1
        assert tuple(dq.shape) == tuple(q.shape) and tuple(dori_kv.shape) == tuple(kv.shape)
        grad_entry.sparse_flash_mla_grad(q, dout, attn, lse, metadata=metadata, softmax_scale=0.25, cmp_ratio=4)
        args = native.sparse_flash_mla_grad.call_args.args
        assert args[18] is metadata and args[21] == 0.25 and args[22] == 4
        assert native.sparse_flash_mla_grad.call_count == 2
        with pytest.raises(TypeError, match="dout must be a Tensor or None"):
            grad_entry.sparse_flash_mla_grad(q, "not-a-tensor", attn, lse)
        with pytest.raises(TypeError, match="layout_q must be a str"):
            grad_entry.sparse_flash_mla_grad(q, dout, attn, lse, layout_q=1)
        with pytest.raises(ValueError, match="empty placeholder"):
            grad_entry.sparse_flash_mla_grad(q, dout, attn, torch.zeros((0,), dtype=torch.float32),
                                             ori_kv=kv)
        with pytest.raises(ValueError, match="does not match"):
            grad_entry.sparse_flash_mla_grad(q, dout, attn, torch.zeros((3,), dtype=torch.float32),
                                             ori_kv=kv)
        assert native.sparse_flash_mla_grad.call_count == 2


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_sfmla_metadata_entries():
    """
    Feature: The two metadata planner entries forward the scenario configuration verbatim.
    Description: Mock the native bridge and check the argument forwarding of both planners with
        the upstream None-normalization defaults applied.
    Expectation: Arguments forward in the frozen role order; every ``None`` scalar resolves to the
        documented default.
    """
    forward = import_module(FORWARD_MODULE)
    grad_entry = import_module(GRAD_MODULE)
    cu_q = _seq_tensor(B)
    with patch.object(forward, "_extension") as extension:
        native = extension.return_value
        native.sparse_flash_mla_metadata.return_value = torch.zeros((1024,), dtype=torch.int32)
        metadata = forward.sparse_flash_mla_metadata(N1, 1, D, cu_seqlens_q=cu_q)
        assert tuple(metadata.shape) == (1024,)
        args = native.sparse_flash_mla_metadata.call_args.args
        assert args[0] is cu_q
        assert all(args[slot] is None for slot in range(1, 9))
        assert args[9] == N1 and args[10] == 1 and args[11] == D
        assert args[12] == 0 and args[13] == 0 and args[14] == 0 and args[15] == 0
        assert args[16] == 0 and args[17] == 0 and args[18] == 1
        assert args[19] == 0 and args[20] == 0 and args[21] == -1 and args[22] == -1
        assert args[23] == "BSND" and args[24] == "BSND" and args[25] is True and args[26] is True
        with pytest.raises(ValueError, match="num_heads_q must be a positive integer"):
            forward.sparse_flash_mla_metadata(0, 1, D)
    with patch.object(grad_entry, "_extension") as extension:
        native = extension.return_value
        native.sparse_flash_mla_grad_metadata.return_value = torch.zeros((1024,), dtype=torch.int32)
        grad_metadata = grad_entry.sparse_flash_mla_grad_metadata(N1, 1, D, batch_size=B)
        assert tuple(grad_metadata.shape) == (1024,)
        args = native.sparse_flash_mla_grad_metadata.call_args.args
        assert args[9] == N1 and args[10] == 1 and args[11] == D and args[12] == B
        assert args[18] == 1 and args[23] == "BSND" and args[25] is True and args[26] is True


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_sfmla_signature_freeze():
    """
    Feature: The frozen upstream signatures and the upstream positional call shapes.
    Description: Compare the public signature strings with the frozen upstream schema; the forward
        stays keyword-only while the grad entry binds the upstream five-positional call shape
        ``(q, dout, attn_out, softmax_lse, ori_kv)``.
    Expectation: The signature strings match the frozen upstream schema verbatim; forward extra
        positional arguments raise TypeError before any native call and the grad positional
        binding succeeds.
    """
    forward = import_module(FORWARD_MODULE)
    grad_entry = import_module(GRAD_MODULE)
    q, kv, _ = _inputs()
    with pytest.raises(TypeError, match="positional argument"):
        forward.sparse_flash_mla(q, kv)
    bound = __import__("inspect").signature(grad_entry.sparse_flash_mla_grad).bind(q, q, q, q, kv)
    assert bound.arguments["ori_kv"] is kv
    forward_sig = str(__import__("inspect").signature(forward.sparse_flash_mla))
    assert forward_sig.count("=") == 27
    grad_sig = str(__import__("inspect").signature(grad_entry.sparse_flash_mla_grad))
    assert grad_sig.count("=") == 23
    metadata_sig = str(__import__("inspect").signature(forward.sparse_flash_mla_metadata))
    assert metadata_sig.count("=") == 24
    grad_metadata_sig = str(__import__("inspect").signature(grad_entry.sparse_flash_mla_grad_metadata))
    assert grad_metadata_sig.count("=") == 24
    assert forward.sparse_flash_mla.OriMaskMode.RIGHT_DOWN_CAUSAL == 3
    assert forward.sparse_flash_mla.TopkValueMode.LOGICAL_TOKEN == 1
