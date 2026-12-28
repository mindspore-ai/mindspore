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
"""MSAdapter-side public contract and on-device accuracy for the GBSA operator family.

Chip scope: the vendored upstream product table marks GenericBlockSparseAttention supported
on Ascend 950PR/950DT, Atlas A3 and Atlas A2, so unlike the omni aggregate-hidden suite this
one runs on-device instead of skipping.

Build-verified recipe (CANN 9.3.0-beta.1, Ascend 950DT): the forward runs with ``TND`` query
+ ``PA_BBND`` paged KV (page size == ``block_shape[1]``), ``layout_sparse_pattern=4``,
``mask_mode=1`` (``mask_mode=0`` and dense ``TND`` KV are rejected by this build), the planner
metadata pre-computed with the same attributes, int64 ``cu_seqlens_q`` and int32
``seqused_kv``. The numeric gate is the float64 documented-semantics reference
(``gbsa_reference.py``).

The gradient operator is mechanically exercised end-to-end on this host but is not
automatable here: this build's grad only accepts ``layout_sparse_pattern=1`` with equal
query/KV layouts and a non-empty LSE, while the forward cannot return an LSE
(``returnSoftmaxlse=1`` is rejected for this SoC) and dense KV layouts are rejected —
the three gates cannot hold together. See the grad test's skip reason and the PIN json.
"""
import inspect
import os

import numpy as np
import pytest

from gbsa_reference import forward_reference

from tests.mark_utils import arg_mark

FROZEN_FORWARD_SIGNATURE = (
    "(q, k, v, sparse_block_idx, sparse_block_count, block_shape, *, metadata=None, attn_mask=None, "
    "q_dequant_scale=None, k_dequant_scale=None, v_dequant_scale=None, p_quant_scale=None, cu_seqlens_q=None, "
    "cu_seqlens_kv=None, seqused_q=None, seqused_kv=None, block_table=None, layout_q='TND', layout_kv='PA_BBND', "
    "layout_sparse_pattern=4, softmax_scale=0.0, mask_mode=1, quant_mode=0, dst_type_max=0.0, softmax_precision=1, "
    "win_left=-1, win_right=-1, return_softmax_lse=False, residual_block_mode=0, is_consistent_topk=False, "
    "attention_out_dtype=None)")
FROZEN_GRAD_SIGNATURE = (
    "(q, k, v, dout, attn_out, softmax_lse, sparse_block_idx, sparse_block_count, block_shape, *, metadata=None, "
    "attn_mask=None, cu_seqlens_q=None, cu_seqlens_kv=None, seqused_q=None, seqused_kv=None, layout_q='TND', "
    "layout_kv='TND', layout_sparse_pattern=1, softmax_scale=1.0, mask_mode=1, softmax_precision=0, win_left=-1, "
    "win_right=-1, residual_block_mode=0, is_consistent_topk=False)")
FROZEN_METADATA_SIGNATURE = (
    "(sparse_block_idx, sparse_block_count, num_heads_q, num_heads_kv, head_dim, block_shape, *, cu_seqlens_q=None, "
    "cu_seqlens_kv=None, seqused_q=None, seqused_kv=None, max_seqlen_q=-1, max_seqlen_kv=-1, layout_q='TND', "
    "layout_kv='PA_BBND', layout_sparse_pattern=4, mask_mode=1, quant_mode=0, softmax_precision=1, win_left=-1, "
    "win_right=-1, residual_block_mode=0, is_consistent_topk=False)")

RTOL = 2e-2
ATOL = 2e-2
MSAS_MAGIC = 0x5341534D


def _device():
    return int(os.environ.get("DEVICE_ID", "0"))


def _paged_case(q_lens, kv_lens, num_heads, num_kv_heads, head_dim, block_y, seed=7):
    """A legal paged KV case for the build-verified recipe (causal, pattern=4).

    The KV cache holds ``ceilDiv(kv_len, block_y)``-sized pages of ``block_y`` slots per
    batch, zero-padded beyond the real length; token t of batch b lives at
    ``k_page[page_of(t), t % block_y, head, :]`` with the page table mapping pages in order.
    The sparse plan selects, per query token, every KV block intersecting the causal window.
    """
    import msadapter as torch

    rng = np.random.default_rng(seed)
    total_q = sum(q_lens)
    pages_per_batch = [(kv + block_y - 1) // block_y for kv in kv_lens]
    num_blocks = sum(pages_per_batch)
    page = block_y
    j = max((kv + block_y - 1) // block_y for kv in kv_lens)
    idx = np.full((num_kv_heads, total_q, j), -1, dtype=np.int32)
    cnt = np.zeros((num_kv_heads, total_q), dtype=np.int32)
    kv_dense = rng.standard_normal((sum(kv_lens), num_kv_heads, head_dim)).astype(np.float16)
    v_dense = rng.standard_normal((sum(kv_lens), num_kv_heads, head_dim)).astype(np.float16)
    page_kv = np.zeros((num_blocks, page, num_kv_heads, head_dim), dtype=np.float16)
    page_v = np.zeros((num_blocks, page, num_kv_heads, head_dim), dtype=np.float16)
    page_cursor = 0
    kv_cursor = 0
    for b, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
        history = kv_len - q_len
        q_begin = sum(q_lens[:b])
        for slot in range(pages_per_batch[b]):
            tokens = min(kv_len - slot * block_y, block_y)
            page_kv[page_cursor + slot, :tokens, :, :] = kv_dense[kv_cursor + slot * block_y:
                                                                  kv_cursor + slot * block_y + tokens]
            page_v[page_cursor + slot, :tokens, :, :] = v_dense[kv_cursor + slot * block_y:
                                                                kv_cursor + slot * block_y + tokens]
        for t in range(q_len):
            visible = history + t + 1
            blocks = min((visible + block_y - 1) // block_y, j)
            global_q = q_begin + t
            for kv_h in range(num_kv_heads):
                idx[kv_h, global_q, :blocks] = range(blocks)
                cnt[kv_h, global_q] = blocks
        page_cursor += pages_per_batch[b]
        kv_cursor += kv_len
    cu = np.array([0] + list(np.cumsum(q_lens)), dtype=np.int64)
    cu_kv = np.array([0] + list(np.cumsum(kv_lens)), dtype=np.int64)
    seq_kv = np.array(kv_lens, dtype=np.int32)
    # block_table is (B, maxNumBlocksPerBatch); unused trailing slots point at page 0 (>=0 per doc).
    max_pages = max(pages_per_batch)
    table_rows = []
    offset = 0
    for count in pages_per_batch:
        row = list(range(offset, offset + count)) + [0] * (max_pages - count)
        table_rows.append(row)
        offset += count
    table = np.array(table_rows, dtype=np.int32)
    return {
        "q": torch.tensor(rng.standard_normal((total_q, num_heads, head_dim)).astype(np.float16)),
        "k_page": torch.tensor(page_kv), "v_page": torch.tensor(page_v),
        "k_dense": torch.tensor(kv_dense), "v_dense": torch.tensor(v_dense),
        "idx": idx, "idx_t": torch.tensor(idx), "cnt": cnt, "cnt_t": torch.tensor(cnt),
        "cu": torch.tensor(cu), "cu_kv": cu_kv, "seq_kv": torch.tensor(seq_kv),
        "table": torch.tensor(table),
        "block_shape": [1, block_y], "scale": head_dim ** -0.5,
        "q_lens": q_lens, "kv_lens": kv_lens,
        "num_heads": num_heads, "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
    }


def _plan_metadata(case):
    """Planner metadata for the fwd configuration (pattern=4, TND q + PA_BBND kv)."""
    from cann_ops_transformer import generic_block_sparse_attention_metadata

    return generic_block_sparse_attention_metadata(
        case["idx_t"], case["cnt_t"], case["num_heads"], case["num_kv_heads"], case["head_dim"],
        case["block_shape"], cu_seqlens_q=case["cu"], seqused_kv=case["seq_kv"],
        max_seqlen_q=max(case["q_lens"]), max_seqlen_kv=max(case["kv_lens"]),
        layout_kv="PA_BBND", mask_mode=1)


def _run_forward(case, metadata):
    """The build-verified forward recipe: TND q + PA_BBND paged KV, causal, pattern=4."""
    import mindspore as ms

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    from cann_ops_transformer import generic_block_sparse_attention

    return generic_block_sparse_attention(
        case["q"], case["k_page"], case["v_page"], case["idx_t"], case["cnt_t"], case["block_shape"],
        metadata=metadata, cu_seqlens_q=case["cu"], seqused_kv=case["seq_kv"], block_table=case["table"],
        layout_kv="PA_BBND", softmax_scale=case["scale"], mask_mode=1)


def _paged_to_dense_reference_inputs(case):
    """Dense per-batch KV views matching the paged cache content, for the reference."""
    k_pages = case["k_page"].asnumpy()
    v_pages = case["v_page"].asnumpy()
    block_y = case["block_shape"][1]
    ks, vs = [], []
    cursor = 0
    for kv_len in case["kv_lens"]:
        pages = (kv_len + block_y - 1) // block_y
        tokens = k_pages[cursor:cursor + pages].reshape(-1, *k_pages.shape[2:])[:kv_len]
        tokens_v = v_pages[cursor:cursor + pages].reshape(-1, *v_pages.shape[2:])[:kv_len]
        ks.append(tokens)
        vs.append(tokens_v)
        cursor += pages
    return np.concatenate(ks, axis=0), np.concatenate(vs, axis=0)


def _assert_close(actual, expected, label):
    actual_np = np.asarray(actual.asnumpy(), dtype=np.float64)
    expected_np = np.asarray(expected, dtype=np.float64)
    np.testing.assert_allclose(actual_np, expected_np, rtol=RTOL, atol=ATOL,
                               err_msg=f"{label} diverges from the float64 reference")


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_alias_and_signature():
    """
    Feature: cann_ops_transformer generic block-sparse attention public contract.
    Description: Check the nested and top-level spellings and the exact frozen upstream signatures.
    Expectation: The same-tree spelling resolves to one function; the top-level alias exposes the
        frozen upstream signature; the pybind bridge exposes the three native entries.
    """
    import mindspore as ms
    from mindspore.msa_thirdparty._extension import load_extension
    from mindspore.msa_thirdparty import cann_ops_transformer
    from cann_ops_transformer.ops.attention.generic_block_sparse_attention import generic_block_sparse_attention \
        as nested_entry

    assert callable(cann_ops_transformer.generic_block_sparse_attention)
    assert (str(inspect.signature(cann_ops_transformer.generic_block_sparse_attention))
            == str(inspect.signature(nested_entry)))
    assert str(inspect.signature(nested_entry)) == FROZEN_FORWARD_SIGNATURE
    grad_entry = cann_ops_transformer.generic_block_sparse_attention_grad
    assert str(inspect.signature(grad_entry)) == FROZEN_GRAD_SIGNATURE
    metadata_entry = cann_ops_transformer.generic_block_sparse_attention_metadata
    assert str(inspect.signature(metadata_entry)) == FROZEN_METADATA_SIGNATURE
    assert nested_entry.MaskMode.CAUSAL == 1
    assert nested_entry.QuantMode.NO_QUANT == 0
    pybind = load_extension().cann_ops_transformer
    assert callable(pybind.generic_block_sparse_attention)
    assert callable(pybind.generic_block_sparse_attention_metadata)
    assert callable(pybind.generic_block_sparse_attention_grad)
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_rejects_invalid_arguments():
    """
    Feature: Documented pre-dispatch validation.
    Description: Check the shared contract checks, which fire before any native launch.
    Expectation: Contract violations raise the documented error types and messages.
    """
    import mindspore as ms
    import msadapter as torch
    from cann_ops_transformer import generic_block_sparse_attention

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    case = _paged_case([24], [48], 1, 1, 128, 128)
    with pytest.raises(TypeError, match="v must be a Tensor or None"):
        generic_block_sparse_attention(case["q"], case["k_page"], "not-a-tensor", case["idx_t"],
                                       case["cnt_t"], [1, 128])
    with pytest.raises(ValueError, match="block_shape is required and must be"):
        generic_block_sparse_attention(case["q"], case["k_page"], case["v_page"], case["idx_t"],
                                       case["cnt_t"], [128])
    with pytest.raises(ValueError, match="block_shape entries must be positive integers"):
        generic_block_sparse_attention(case["q"], case["k_page"], case["v_page"], case["idx_t"],
                                       case["cnt_t"], [1, 0])
    with pytest.raises(ValueError, match="quant_mode=4 requires q_dequant_scale"):
        generic_block_sparse_attention(case["q"], case["k_page"], case["v_page"], case["idx_t"],
                                       case["cnt_t"], [1, 128], quant_mode=4)
    with pytest.raises(ValueError, match="quant_mode=8 requires K and V to have the same dtype"):
        generic_block_sparse_attention(case["q"], case["k_page"], case["v_page"].astype(torch.bfloat16),
                                       case["idx_t"], case["cnt_t"], [1, 128], quant_mode=8)
    with pytest.raises(ValueError, match="attention_out_dtype must be specified when quant_mode != NO_QUANT"):
        generic_block_sparse_attention(case["q"], case["k_page"], case["v_page"], case["idx_t"],
                                       case["cnt_t"], [1, 128], quant_mode=1)
    with pytest.raises(TypeError, match="attention_out_dtype must be float16 or bfloat16"):
        generic_block_sparse_attention(case["q"], case["k_page"], case["v_page"], case["idx_t"],
                                       case["cnt_t"], [1, 128], quant_mode=1, attention_out_dtype=ms.float32)
    with pytest.raises(TypeError, match="layout_q must be a str"):
        generic_block_sparse_attention(case["q"], case["k_page"], case["v_page"], case["idx_t"],
                                       case["cnt_t"], [1, 128], layout_q=1)
    with pytest.raises(TypeError, match="positional argument"):
        generic_block_sparse_attention(case["q"], case["k_page"], case["v_page"], case["idx_t"],
                                       case["cnt_t"], [1, 128], case["cu"])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_planner_schedule():
    """
    Feature: The metadata planner entry on device.
    Description: Plan the forward schedule for the build-verified configuration and check the
        upstream metadata protocol header (MSAS magic and an integer version) plus the frozen
        int32 [1024] capacity.
    Expectation: The planner returns the frozen int32 [1024] tensor whose first word is the
        MSAS magic and whose second word is a positive protocol version.
    """
    import mindspore as ms

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    case = _paged_case([24, 40], [48, 56], 2, 1, 128, 128)
    metadata = _plan_metadata(case)
    assert tuple(metadata.shape) == (1024,)
    header = metadata.asnumpy()[:2].tolist()
    assert header[0] == MSAS_MAGIC, f"metadata magic {header} is not MSAS"
    assert isinstance(header[1], int) and header[1] > 0, f"metadata version {header} is not positive"


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_forward_paged_causal():
    """
    Feature: Causal block-sparse attention over a paged KV cache.
    Description: Run the build-verified forward recipe (TND query, PA_BBND paged KV with page
        size == block_shape[1], planner metadata, pattern=4, causal) on a two-batch case and
        compare against the float64 documented-semantics reference.
    Expectation: The attention output matches the reference within the diagnostic tolerance.
    """
    case = _paged_case([24, 40], [48, 56], 1, 1, 128, 128)
    metadata = _plan_metadata(case)
    attn, lse = _run_forward(case, metadata)
    k_dense, v_dense = _paged_to_dense_reference_inputs(case)
    ref_out, _ = forward_reference(case["q"].asnumpy().astype(np.float64), k_dense.astype(np.float64),
                                   v_dense.astype(np.float64), case["cu"], case["cu_kv"],
                                   case["idx"], case["cnt"], case["block_shape"], case["scale"], mask_mode=1)
    _assert_close(attn, ref_out, "attention output")
    assert lse.asnumpy().size == 0


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_forward_paged_causal_gqa():
    """
    Feature: Grouped-query attention with a shared sparse pattern.
    Description: Two query heads share one KV head (GQA group size 2) on the paged recipe;
        query heads inside one group share the sparse pattern per the upstream contract.
    Expectation: The attention output matches the reference within the diagnostic tolerance.
    """
    case = _paged_case([32], [64], 2, 1, 128, 128)
    metadata = _plan_metadata(case)
    attn, lse = _run_forward(case, metadata)
    k_dense, v_dense = _paged_to_dense_reference_inputs(case)
    ref_out, _ = forward_reference(case["q"].asnumpy().astype(np.float64), k_dense.astype(np.float64),
                                   v_dense.astype(np.float64), case["cu"], case["cu_kv"],
                                   case["idx"], case["cnt"], case["block_shape"], case["scale"], mask_mode=1)
    _assert_close(attn, ref_out, "attention output")
    assert lse.asnumpy().size == 0


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_grad_on_device_build_blocked():
    """
    Feature: On-device verification of the gradient operator.
    Description: Attempt the gradient through the documented working recipe observed once on
        this host (pattern=1 re-encoded plan, TND/TND dense tensors, real reference LSE,
        planner metadata, softmax_precision=0).
    Expectation: Skipped on this CANN build: the grad requires layoutQ == layoutKv and a
        non-empty LSE, the forward rejects ``returnSoftmaxlse=1`` for this SoC and rejects
        dense TND KV, so no single configuration satisfies all gates together; the grad's
        internal metadata re-planning (pattern=1) is also non-deterministic on this build.
        The mechanical end-to-end grad run is recorded in the PIN json; automated numeric
        verification stays pending on a CANN build whose gates match its documentation.
    """
    pytest.skip(
        "GenericBlockSparseAttentionGrad is not deterministically runnable on CANN 9.3.0-beta.1 "
        "/ Ascend 950DT: the grad requires layoutQ == layoutKv, a non-empty softmax_lse and "
        "layout_sparse_pattern=1, while the forward rejects returnSoftmaxlse=1 for this SoC and "
        "rejects dense TND KV (Unsupported layoutKv=TND on this platform); the pattern=1 "
        "metadata re-plan inside the grad is additionally non-deterministic on this build. "
        "The grad TU/wrapper are exercised by the CPU mock UT; the one successful on-device "
        "mechanical run is recorded in upstream_generic_block_sparse_attention.json")
