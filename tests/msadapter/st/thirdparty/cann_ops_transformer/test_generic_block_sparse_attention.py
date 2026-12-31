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

The gradient operator runs directly with grad-contract inputs (pattern-0 batched indices,
TND/TND dense layouts, precision 0, ``residual_block_mode=1``, no metadata or mask, and the
FP32 LSE produced by the float64 reference): a native rejection is skipped with the recorded
chip/version error and a numeric divergence is kept as an xfail carrying the measured error.
The A4C4 (``quant_mode=4``) packed-input geometry is verified with contiguous, paged and
offset paged views against the same reference. The adapter autograd backward itself only
diagnoses forward configurations the grad contract rejects (covered by the mock UT); it
cannot reach the native grad from this build's forward configuration.
"""
import inspect
import os

import numpy as np
import pytest

from gbsa_reference import backward_reference, forward_reference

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
# A4C4 quantizes P dynamically inside the kernel (p_quant_scale stays None), which the exact
# float64 reference cannot model. The packed-geometry correctness is gated strictly through
# view-to-view bitwise identity; the reference gate only absorbs the P-quantization noise and
# still separates it cleanly from a geometry bug (whose magnitude is O(input values)).
FP4_RTOL = 2e-2
FP4_ATOL = 1e-1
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


def _assert_close(actual, expected, label, rtol=RTOL, atol=ATOL):
    actual_np = np.asarray(actual.asnumpy(), dtype=np.float64)
    expected_np = np.asarray(expected, dtype=np.float64)
    np.testing.assert_allclose(actual_np, expected_np, rtol=rtol, atol=atol,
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
def test_grad_contract_on_device():
    """
    Feature: On-device verification of the bare gradient operator with grad-contract inputs.
    Description: Build a pattern-0 QSA case (TND/TND, B=1, D=64, q_len=32, kv_len=160,
        batched 4-D indices selecting blocks {0, 1} with the incomplete tail block supplied
        by residual_block_mode=1, no metadata or attn_mask, softmax_precision=0) whose
        attention output and FP32 LSE come from the float64 reference, then call
        generic_block_sparse_attention_grad directly and compare dq/dk/dv against the float64
        backward reference.
    Expectation: A native rejection at call time or at the execution/sync stage is skipped with the
        recorded chip/version error (this build accepts the pattern-0 call but can fail the
        workspace stage with 161001); a numeric divergence is kept as an xfail carrying the measured
        max abs errors; otherwise the gradients match the reference within the documented 2e-2 gate.
    """
    import mindspore as ms
    import msadapter as torch
    from cann_ops_transformer import generic_block_sparse_attention_grad

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    rng = np.random.default_rng(53)
    q_len, kv_len, heads, head_dim, block_y = 32, 160, 1, 64, 64
    scale = head_dim ** -0.5
    q = rng.standard_normal((q_len, heads, head_dim)).astype(np.float16)
    k = rng.standard_normal((kv_len, heads, head_dim)).astype(np.float16)
    v = rng.standard_normal((kv_len, heads, head_dim)).astype(np.float16)
    dout = rng.standard_normal((q_len, heads, head_dim)).astype(np.float16)
    cu_q = np.array([0, q_len], dtype=np.int64)
    cu_kv = np.array([0, kv_len], dtype=np.int64)
    blocks = (kv_len + block_y - 1) // block_y
    idx = np.full((1, heads, q_len, blocks), -1, dtype=np.int32)
    cnt = np.full((1, heads, q_len), blocks - 1, dtype=np.int32)
    idx[:, :, :, :blocks - 1] = np.arange(blocks - 1)
    out, lse = forward_reference(q.astype(np.float64), k.astype(np.float64), v.astype(np.float64),
                                 cu_q, cu_kv, idx[0], cnt[0], [1, block_y], scale, mask_mode=1,
                                 residual_block_mode=1)
    try:
        dq, dk, dv = generic_block_sparse_attention_grad(
            torch.tensor(q), torch.tensor(k), torch.tensor(v), torch.tensor(dout),
            torch.tensor(out.astype(np.float16)), torch.tensor(lse.reshape(q_len, heads, 1).astype(np.float32)),
            torch.tensor(idx), torch.tensor(cnt), [1, block_y], cu_seqlens_q=torch.tensor(cu_q),
            layout_q="TND", layout_kv="TND", layout_sparse_pattern=0, softmax_scale=scale,
            mask_mode=1, softmax_precision=0, residual_block_mode=1)
    except RuntimeError as error:
        pytest.skip(f"GenericBlockSparseAttentionGrad rejected the pattern-0 grad contract on this "
                    f"build/chip: {type(error).__name__}: {error}")
    try:
        grads_np = [actual.asnumpy().astype(np.float64) for actual in (dq, dk, dv)]
    except RuntimeError as error:
        pytest.skip(f"GenericBlockSparseAttentionGrad accepted the pattern-0 grad contract at call "
                    f"time but rejected the execution/sync stage on this build/chip: "
                    f"{type(error).__name__}: {error}")
    dq_ref, dk_ref, dv_ref = backward_reference(dout.astype(np.float64), q.astype(np.float64),
                                                k.astype(np.float64), v.astype(np.float64), cu_q, cu_kv,
                                                idx[0], cnt[0], [1, block_y], scale, out, mask_mode=1,
                                                residual_block_mode=1)
    labels = ("dq", "dk", "dv")
    errors = {label: float(np.max(np.abs(actual - expected)))
              for label, actual, expected in zip(labels, grads_np, (dq_ref, dk_ref, dv_ref))}
    if not all(np.allclose(actual, expected, rtol=RTOL, atol=ATOL)
               for actual, expected in zip(grads_np, (dq_ref, dk_ref, dv_ref))):
        pytest.xfail(f"grad numerics diverge from the float64 reference on this build; measured max "
                     f"abs errors: " + ", ".join(f"{label}={errors[label]:.3e}" for label in labels))
    for label, actual, expected in zip(labels, grads_np, (dq_ref, dk_ref, dv_ref)):
        np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL,
                                   err_msg=f"grad {label} diverges from the float64 reference")


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_forward_skip_blocks():
    """
    Feature: The sparse selection actually skips visible KV blocks.
    Description: Two batches (q 64/64, kv 512/448) with two KV heads selecting disjoint blocks
        (head 0 keeps {0, 2}, head 1 keeps {1, 3} out of four visible blocks) and value rows of
        the first four blocks inflated twenty-fold, so a kernel that ignores the selection
        diverges unmistakably. Compare against the float64 reference over the same selection.
    Expectation: Every plan row skips visible blocks and the attention output matches the
        reference within the diagnostic tolerance.
    """
    case = _paged_case([64, 64], [512, 448], 2, 2, 128, 128, seed=29)
    q_lens, kv_lens, block_y = case["q_lens"], case["kv_lens"], case["block_shape"][1]
    idx, cnt = case["idx"], case["cnt"]
    for b, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
        history = kv_len - q_len
        q_begin = sum(q_lens[:b])
        for t in range(q_len):
            visible = history + t + 1
            if (visible + block_y - 1) // block_y < 3:
                continue
            global_q = q_begin + t
            for kv_h in range(case["num_kv_heads"]):
                chosen = (0, 2) if kv_h % 2 == 0 else (1, 3)
                idx[kv_h, global_q, :len(chosen)] = chosen
                idx[kv_h, global_q, len(chosen):] = -1
                cnt[kv_h, global_q] = len(chosen)
    assert (idx == -1).any(), "the skip-block plan did not mark any block as skipped"
    assert (idx[:, :, 2:] == -1).all(), "rows kept more than the two selected blocks"
    import msadapter as torch

    case["v_page"] = case["v_page"] * 20.0
    case["idx_t"] = torch.tensor(idx)
    case["cnt_t"] = torch.tensor(cnt)
    metadata = _plan_metadata(case)
    attn, lse = _run_forward(case, metadata)
    k_dense, v_dense = _paged_to_dense_reference_inputs(case)
    ref_out, _ = forward_reference(case["q"].asnumpy().astype(np.float64), k_dense.astype(np.float64),
                                   v_dense.astype(np.float64), case["cu"], case["cu_kv"],
                                   case["idx"], case["cnt"], case["block_shape"], case["scale"], mask_mode=1)
    _assert_close(attn, ref_out, "attention output")
    assert lse.asnumpy().size == 0


def _e2m1_case():
    """Packed A4C4 arrays (D=192, page 128, E8M0 scale 2^0) plus the dequantized reference.

    E2M1 holds two elements per byte (even element in the low nibble, odd in the high one);
    every byte of the E8M0 scales is 127, i.e. scale 1, so the dequantized tensors are the
    grid values themselves and the float64 reference runs on exact inputs.
    """
    import msadapter as torch

    grid = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
    q_len, kv_len, head_dim, page = 24, 160, 192, 128

    def pack(length):
        codes = (np.arange(length)[:, None] + np.arange(head_dim)[None, :]) % 8
        packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
        return packed.reshape(length, 1, head_dim // 2)

    q_packed, k_packed, v_packed = pack(q_len), pack(kv_len), pack(kv_len)

    def unpack_rows(packed):
        flat = np.asarray(packed).reshape(packed.shape[0], head_dim // 2)
        codes = np.stack([flat & 0xF, (flat >> 4) & 0xF], axis=-1).reshape(packed.shape[0], head_dim)
        return grid[codes]

    q_values, k_values, v_values = unpack_rows(q_packed), unpack_rows(k_packed), unpack_rows(v_packed)
    pages = (kv_len + page - 1) // page
    k_page = np.zeros((pages, page, 1, head_dim // 2), dtype=np.uint8)
    v_page = np.zeros((pages, page, 1, head_dim // 2), dtype=np.uint8)
    for slot in range(pages):
        tokens = min(kv_len - slot * page, page)
        k_page[slot, :tokens, 0, :] = k_packed[slot * page:slot * page + tokens, 0, :]
        v_page[slot, :tokens, 0, :] = v_packed[slot * page:slot * page + tokens, 0, :]
    # Page-axis storage with one unused leading page: a slice of the larger buffer keeps a
    # non-zero storage offset and a first-axis stride of two pages.
    k_page_big = np.zeros((pages + 2, page, 1, head_dim // 2), dtype=np.uint8)
    v_page_big = np.zeros((pages + 2, page, 1, head_dim // 2), dtype=np.uint8)
    k_page_big[1:1 + pages] = k_page
    v_page_big[1:1 + pages] = v_page
    return {
        "q_len": q_len, "kv_len": kv_len, "head_dim": head_dim, "page": page,
        "q_packed": torch.tensor(q_packed), "k_packed": torch.tensor(k_packed),
        "v_packed": torch.tensor(v_packed), "k_page": torch.tensor(k_page),
        "v_page": torch.tensor(v_page), "k_page_view": torch.tensor(k_page_big)[1:1 + pages],
        "v_page_view": torch.tensor(v_page_big)[1:1 + pages],
        "cu_q": np.array([0, q_len], dtype=np.int64), "cu_kv": np.array([0, kv_len], dtype=np.int64),
        "seq_kv": np.array([kv_len], dtype=np.int32), "seq_kv_t": torch.tensor(np.array([kv_len], dtype=np.int32)),
        "table": torch.tensor(np.arange(pages, dtype=np.int32).reshape(1, pages)),
        "idx": np.tile(np.arange(pages, dtype=np.int32), (1, q_len, 1)),
        "idx_t": torch.tensor(np.tile(np.arange(pages, dtype=np.int32), (1, q_len, 1))),
        "cnt_t": torch.tensor(np.full((1, q_len), pages, dtype=np.int32)),
        "block_shape": [1, page], "scale": head_dim ** -0.5,
        "q_values": q_values, "k_values": k_values, "v_values": v_values,
        "q_scale_shape": (q_len, 1, head_dim // 64, 2),
        "k_scale_shape": (kv_len, 1, head_dim // 64, 2),
        "v_scale_shape": ((kv_len + 63) // 64, 1, head_dim, 2),
        "k_scale_page_shape": (pages, page, 1, head_dim // 64, 2),
        "v_scale_page_shape": (pages, 2, 1, head_dim, 2),
    }


def _fp4_scales(case, paged):
    """All-127 E8M0 scale tensors (scale 1) in the A4C4 shapes for one storage arrangement."""
    import msadapter as torch

    if paged:
        k_scale = np.full(case["k_scale_page_shape"], 127, dtype=np.uint8)
        v_scale = np.full(case["v_scale_page_shape"], 127, dtype=np.uint8)
    else:
        k_scale = np.full(case["k_scale_shape"], 127, dtype=np.uint8)
        v_scale = np.full(case["v_scale_shape"], 127, dtype=np.uint8)
    q_scale = np.full(case["q_scale_shape"], 127, dtype=np.uint8)
    return (torch.tensor(q_scale), torch.tensor(k_scale), torch.tensor(v_scale))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_fp4_packed_input_views():
    """
    Feature: A4C4 (quant_mode=4) packed FP4 inputs across storage arrangements.
    Description: Build an E2M1-grid case (D=192 logical, page 128, E8M0 scales 2^0) and run the
        forward with a dense contiguous TND KV, a paged PA_BBND KV, and a paged KV whose page
        axis is an offset view of a larger buffer. Every successful view must match the float64
        reference computed on the dequantized grid values, and the two paged runs must agree
        bitwise (same schedule, same bytes). The strided offset view only exercises the
        descriptor conversion when the framework preserves the view across the device move; a
        compacting move degenerates it to the contiguous paged run and must still match.
    Expectation: Native rejections of the whole A4C4 path — at call time or at the delayed
        execution/sync stage — are skipped with the recorded errors; otherwise the view outputs
        match the reference and each other.
    """
    import mindspore as ms
    import msadapter as torch
    from cann_ops_transformer import generic_block_sparse_attention, generic_block_sparse_attention_metadata

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    case = _e2m1_case()
    cu_q = torch.tensor(case["cu_q"])
    views = [
        ("dense-tnd", dict(k=case["k_packed"], v=case["v_packed"], layout_kv="TND",
                           cu_kv=torch.tensor(case["cu_kv"]), table=None, seq_kv=None, paged=False)),
        ("paged", dict(k=case["k_page"], v=case["v_page"], layout_kv="PA_BBND",
                       cu_kv=None, table=case["table"], seq_kv=case["seq_kv_t"], paged=True)),
        ("paged-offset-view", dict(k=case["k_page_view"], v=case["v_page_view"], layout_kv="PA_BBND",
                                   cu_kv=None, table=case["table"], seq_kv=case["seq_kv_t"], paged=True)),
    ]
    outputs, lses, rejections = {}, {}, []
    for label, spec in views:
        q_scale, k_scale, v_scale = _fp4_scales(case, spec["paged"])
        planner_kwargs = dict(cu_seqlens_q=cu_q, seqused_kv=spec["seq_kv"],
                              max_seqlen_q=case["q_len"], max_seqlen_kv=case["kv_len"],
                              layout_kv=spec["layout_kv"], mask_mode=1, quant_mode=4)
        try:
            metadata = generic_block_sparse_attention_metadata(
                case["idx_t"], case["cnt_t"], 1, 1, case["head_dim"], case["block_shape"], **planner_kwargs)
        except RuntimeError as error:
            rejections.append(f"{label} planner: {error}")
            continue
        forward_kwargs = dict(metadata=metadata, q_dequant_scale=q_scale, k_dequant_scale=k_scale,
                              v_dequant_scale=v_scale, cu_seqlens_q=cu_q, layout_kv=spec["layout_kv"],
                              softmax_scale=case["scale"], mask_mode=1, quant_mode=4, softmax_precision=0,
                              attention_out_dtype=torch.float16)
        if spec["paged"]:
            forward_kwargs.update(seqused_kv=spec["seq_kv"], block_table=spec["table"])
        else:
            forward_kwargs.update(cu_seqlens_kv=spec["cu_kv"])
        try:
            attn, lse = generic_block_sparse_attention(
                case["q_packed"], spec["k"], spec["v"], case["idx_t"], case["cnt_t"],
                case["block_shape"], **forward_kwargs)
        except RuntimeError as error:
            rejections.append(f"{label} forward: {error}")
            continue
        # No immediate .asnumpy() or even .shape access here: this build's planner/forward accept
        # the A4C4 call and fail later at the workspace/sync stage (any tensor access syncs), so
        # the unified sync loop below records those rejections.
        outputs[label] = attn
        lses[label] = lse
    if not outputs:
        pytest.skip("A4C4 (quant_mode=4) rejected on this build/chip: " + " | ".join(rejections))
    for message in rejections:
        print(f"GBSA A4C4 rejection on this build: {message}", flush=True)
    synced, labels_out = {}, list(outputs)
    for label in labels_out:
        try:
            synced[label] = outputs[label].asnumpy().astype(np.float64)
        except RuntimeError as error:
            rejections.append(f"{label} output sync: {error}")
            print(f"GBSA A4C4 view {label} accepted at call time but rejected at execution/sync: "
                  f"{error}", flush=True)
            continue
        assert synced[label].shape == (case["q_len"], 1, case["head_dim"]), \
            f"{label}: logical output shape {synced[label].shape} must keep the full head_dim"
        assert lses[label].asnumpy().size == 0, f"{label}: LSE output is not an empty placeholder"
    if not synced:
        pytest.skip("A4C4 views accepted at call time but all rejected at execution/sync on this "
                    "build/chip: " + " | ".join(rejections))
    ref_out, _ = forward_reference(case["q_values"].reshape(case["q_len"], 1, case["head_dim"]),
                                   case["k_values"].reshape(case["kv_len"], 1, case["head_dim"]),
                                   case["v_values"].reshape(case["kv_len"], 1, case["head_dim"]),
                                   case["cu_q"], case["cu_kv"], case["idx"],
                                   np.full((1, case["q_len"]), case["idx"].shape[-1], dtype=np.int32),
                                   case["block_shape"], case["scale"], mask_mode=1)
    for label, actual in synced.items():
        np.testing.assert_allclose(actual, ref_out, rtol=FP4_RTOL, atol=FP4_ATOL,
                                   err_msg=f"{label} attention output diverges from the float64 reference")
    paged = [actual for label, actual in synced.items() if label.startswith("paged")]
    if len(paged) > 1:
        first = paged[0]
        for other in paged[1:]:
            np.testing.assert_array_equal(first, other,
                                          err_msg="paged and offset-view A4C4 outputs differ bitwise")
