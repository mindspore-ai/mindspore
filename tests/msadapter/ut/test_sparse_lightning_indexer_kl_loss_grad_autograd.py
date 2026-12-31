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
"""Check the sparse lightning indexer KL-loss grad bridge contract without a native CANN install."""
from importlib import import_module
from unittest.mock import patch

import numpy as np
import pytest

from mindspore import msadapter as torch
from tests.mark_utils import arg_mark

GRAD_MODULE = ("cann_ops_transformer.ops.attention.sparse_lightning_indexer_kl_loss_grad."
               "sparse_lightning_indexer_kl_loss_grad")

T_Q, T_KV, N1, N2, D, TOPK = 8, 6, 2, 1, 128, 4


def _inputs():
    """Small legal TND inputs; every optional stays None upstream."""
    q = np.random.default_rng(7).standard_normal((T_Q, N1, D)).astype(np.float16)
    k = np.random.default_rng(8).standard_normal((T_KV, N2, D)).astype(np.float16)
    w = np.random.default_rng(9).random((T_Q, N1)).astype(np.float32)
    idx = np.zeros((T_Q, N2, TOPK), dtype=np.int32)
    l1 = np.random.default_rng(10).random((T_Q, N2, TOPK)).astype(np.float32)
    return tuple(map(lambda item: torch.tensor(item), (q, k, w, idx, l1)))


def _seq_tensor(lengths=(T_Q,)):
    return torch.tensor(np.array([0] + list(np.cumsum(lengths)), dtype=np.int32))


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_sli_kl_grad_entry_without_optionals():
    """
    Feature: The raw gradient entry forwards arguments without optional tensors.
    Description: Mock the native bridge, call the grad entry with the five required tensors only.
    Expectation: The native call receives the tensors in the frozen role order with every optional
        slot None and the frozen default attributes; the four outputs are returned in order.
    """
    entry = import_module(GRAD_MODULE)
    q, k, w, idx, l1 = _inputs()
    with patch.object(entry, "_extension") as extension:
        native = extension.return_value
        native.sparse_lightning_indexer_kl_loss_grad.return_value = (q * 2, k * 3, w * 5, l1 * 7)
        outputs = entry.sparse_lightning_indexer_kl_loss_grad(q, k, w, idx, l1)
        assert len(outputs) == 4
        assert tuple(outputs[0].shape) == tuple(q.shape)
        args = native.sparse_lightning_indexer_kl_loss_grad.call_args.args
        assert args[0] is q and args[1] is k and args[2] is w and args[3] is idx and args[4] is l1
        assert all(args[slot] is None for slot in range(5, 11))
        assert args[11] == "TND" and args[12] == "TND" and args[13] == 3 and args[14] == 1


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_sli_kl_grad_entry_optionals():
    """
    Feature: The raw gradient entry forwards optional tensors through their native slots.
    Description: Pass the five sequence optionals plus the planner metadata.
    Expectation: The native call receives each optional tensor identity-mapped into its slot.
    """
    entry = import_module(GRAD_MODULE)
    q, k, w, idx, l1 = _inputs()
    cu_q, cu_k = _seq_tensor(), _seq_tensor((T_KV,))
    seq_q = torch.tensor(np.array([T_Q], dtype=np.int32))
    seq_k = torch.tensor(np.array([T_KV], dtype=np.int32))
    residual = torch.tensor(np.array([0], dtype=np.int32))
    metadata = torch.zeros((64,), dtype=torch.int32)
    with patch.object(entry, "_extension") as extension:
        native = extension.return_value
        entry.sparse_lightning_indexer_kl_loss_grad(q, k, w, idx, l1, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                                                    seqused_q=seq_q, seqused_k=seq_k, cmp_residual_k=residual,
                                                    metadata=metadata, mask_mode=0, cmp_ratio=4)
        args = native.sparse_lightning_indexer_kl_loss_grad.call_args.args
        assert args[5] is cu_q and args[6] is cu_k and args[7] is seq_q and args[8] is seq_k
        assert args[9] is residual and args[10] is metadata
        assert args[11] == "TND" and args[12] == "TND" and args[13] == 0 and args[14] == 4


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_sli_kl_grad_validation():
    """
    Feature: The raw gradient entry validates the documented contract on CPU.
    Description: Exercise the documented structural rejections, which must fire before any native
        call.
    Expectation: Contract violations raise the documented error types and messages; no legal call
        is skipped and no invalid call reaches the bridge.
    """
    entry = import_module(GRAD_MODULE)
    q, k, w, idx, l1 = _inputs()
    with patch.object(entry, "_extension") as extension:
        native = extension.return_value
        native.sparse_lightning_indexer_kl_loss_grad.return_value = (q, k, w, l1)
        entry.sparse_lightning_indexer_kl_loss_grad(q, k, w, idx, l1)
        assert native.sparse_lightning_indexer_kl_loss_grad.call_count == 1
        with pytest.raises(TypeError, match="k must be a Tensor or None"):
            entry.sparse_lightning_indexer_kl_loss_grad(q, "not-a-tensor", w, idx, l1)
        with pytest.raises(TypeError, match="attn_softmax_l1_norm must be a Tensor or None"):
            entry.sparse_lightning_indexer_kl_loss_grad(q, k, w, idx, 3.14)
        with pytest.raises(TypeError, match="metadata must be a Tensor or None"):
            entry.sparse_lightning_indexer_kl_loss_grad(q, k, w, idx, l1, metadata=object())
        with pytest.raises(TypeError, match="layout_q must be a str"):
            entry.sparse_lightning_indexer_kl_loss_grad(q, k, w, idx, l1, layout_q=1)
        with pytest.raises(TypeError, match="layout_k must be a str"):
            entry.sparse_lightning_indexer_kl_loss_grad(q, k, w, idx, l1, layout_k=7)
        with pytest.raises(TypeError, match="positional argument"):
            entry.sparse_lightning_indexer_kl_loss_grad(q, k, w, idx, l1, _seq_tensor())
        assert native.sparse_lightning_indexer_kl_loss_grad.call_count == 1


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_sli_kl_metadata_entry():
    """
    Feature: The metadata planner entry forwards the configuration verbatim.
    Description: Mock the native bridge and check both the keyword-provided configuration and the
        upstream None-normalization defaults.
    Expectation: Absent optional tensors are dispatched as defined empty int32 placeholders
        (upstream get_valid_tensor semantics); absent scalars take the frozen upstream defaults.
    """
    entry = import_module(GRAD_MODULE)
    cu_q, cu_k = _seq_tensor(), _seq_tensor((T_KV,))
    residual = torch.tensor(np.array([0], dtype=np.int32))
    with patch.object(entry, "_extension") as extension:
        native = extension.return_value
        native.sparse_lightning_indexer_kl_loss_grad_metadata.return_value = torch.zeros((64,), dtype=torch.int32)
        metadata = entry.sparse_lightning_indexer_kl_loss_grad_metadata(
            N1, N2, D, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, cmp_residual_k=residual, batch_size=1,
            max_seqlen_q=T_Q, max_seqlen_k=T_KV, topk=TOPK, layout_q="TND", layout_k="TND", mask_mode=3,
            cmp_ratio=4)
        assert tuple(metadata.shape) == (64,)
        args = native.sparse_lightning_indexer_kl_loss_grad_metadata.call_args.args
        assert args[0] is cu_q and args[1] is cu_k and args[4] is residual
        # Absent optionals stay None and are dispatched as nullptr descriptors.
        assert args[2] is None and args[3] is None
        assert args[5] == 1 and args[6] == T_Q and args[7] == T_KV
        assert args[8] == N1 and args[9] == N2 and args[10] == D and args[11] == TOPK
        assert args[12] == "TND" and args[13] == "TND" and args[14] == 3 and args[15] == 4
        entry.sparse_lightning_indexer_kl_loss_grad_metadata(N1, N2, D)
        args = native.sparse_lightning_indexer_kl_loss_grad_metadata.call_args.args
        assert all(args[slot] is None for slot in range(5))
        assert args[5] == 0 and args[6] == 0 and args[7] == 0 and args[11] == 0
        assert args[12] == "BSND" and args[13] == "BSND" and args[14] == 0 and args[15] == 1


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_sli_kl_metadata_validation():
    """
    Feature: The metadata planner entry validates the documented contract on CPU.
    Description: Exercise the documented structural rejections before any native call.
    Expectation: Contract violations raise the documented error types and messages; no invalid call
        reaches the bridge.
    """
    entry = import_module(GRAD_MODULE)
    with patch.object(entry, "_extension") as extension:
        native = extension.return_value
        native.sparse_lightning_indexer_kl_loss_grad_metadata.return_value = torch.zeros((64,), dtype=torch.int32)
        with pytest.raises(TypeError, match="cu_seqlens_q must be a Tensor or None"):
            entry.sparse_lightning_indexer_kl_loss_grad_metadata(N1, N2, D, cu_seqlens_q="bad")
        with pytest.raises(TypeError, match="layout_q must be a str"):
            entry.sparse_lightning_indexer_kl_loss_grad_metadata(N1, N2, D, layout_q=0)
        with pytest.raises(TypeError, match="positional argument"):
            entry.sparse_lightning_indexer_kl_loss_grad_metadata(N1, N2, D, _seq_tensor())
        assert native.sparse_lightning_indexer_kl_loss_grad_metadata.call_count == 0


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_sli_kl_signature_freeze():
    """
    Feature: The frozen upstream signatures reject positional keyword arguments.
    Description: Compare the public signature strings with the frozen upstream schema and pass a
        keyword-only argument positionally.
    Expectation: The signature strings match the upstream schema verbatim; extra positional
        arguments raise TypeError before any native call.
    """
    entry = import_module(GRAD_MODULE)
    q, k, w, idx, l1 = _inputs()
    metadata = entry.sparse_lightning_indexer_kl_loss_grad_metadata
    with pytest.raises(TypeError, match="positional argument"):
        entry.sparse_lightning_indexer_kl_loss_grad(q, k, w, idx, l1, _seq_tensor())
    with pytest.raises(TypeError, match="positional argument"):
        metadata(N1, N2, D, _seq_tensor())
    grad_sig = str(__import__("inspect").signature(entry.sparse_lightning_indexer_kl_loss_grad))
    assert grad_sig == ("(q, k, w, sparse_indices, attn_softmax_l1_norm, *, cu_seqlens_q=None, "
                        "cu_seqlens_k=None, seqused_q=None, seqused_k=None, cmp_residual_k=None, "
                        "metadata=None, layout_q='TND', layout_k='TND', mask_mode=3, cmp_ratio=1)")
    metadata_sig = str(__import__("inspect").signature(metadata))
    assert metadata_sig == ("(num_heads_q, num_heads_k, head_dim, *, cu_seqlens_q=None, cu_seqlens_k=None, "
                            "seqused_q=None, seqused_k=None, cmp_residual_k=None, batch_size=None, "
                            "max_seqlen_q=None, max_seqlen_k=None, topk=None, layout_q=None, layout_k=None, "
                            "mask_mode=None, cmp_ratio=None)")
