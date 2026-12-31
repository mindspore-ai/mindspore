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
"""MSAdapter-side public contract and on-device accuracy for the sparse_flash_mla family.

Chip scope: the vendored upstream product table marks SparseFlashMla supported on Ascend 960DT,
950PR/950DT, Atlas A3 and Atlas A2, so the suite runs on-device (Ascend 950DT, CANN
9.3.0-beta.1).

Build-verified recipes:

- sparse TopK over the original KV cache: ``BSND``/``BSND``, ``ori_mask_mode=0`` with
  ``ori_sparse_indices`` + ``ori_topk_length``, ``sinks``, planner metadata pre-computed with the
  same attributes. The numeric gate is the float64 reference (``sparse_flash_mla_reference.py``),
  which mirrors the upstream ATK executor golden: sink-inclusive softmax over the selected rows
  and the ``tsoftmax_grad`` backward chain.
- the CSA scenario: ``TND`` query + ``PA_BBND`` paged KV (official planner example recipe,
  ``ori_mask_mode=4`` window 127/0, ``cmp_mask_mode=3``, ``cmp_ratio=4``, ``cmp_topk=512``).
  The backward runs on the dense ``TND`` views of the same paged cache with a schedule from
  ``sparse_flash_mla_grad_metadata`` -- the paged layouts have no backward per the upstream
  ``sparse_flash_mla_grad_metadata_check.h`` (``layout_q == layout_kv``, ``BSND``/``TND`` only),
  which the autograd rule surfaces as an error (test_paged_kv_has_no_backward).

Contract facts verified on-device and disclosed by the bridge: the gradient kernel consumes a
schedule from ``sparse_flash_mla_grad_metadata`` (the forward schedule makes it produce
silently all-zero gradients), and it consumes the forward LSE (an empty placeholder makes it
produce silently wrong gradients), so the autograd rule always materializes the real LSE.
"""
import inspect
import os

import numpy as np
import pytest

from sparse_flash_mla_reference import backward_csa_reference, backward_sparse_reference
from sparse_flash_mla_reference import forward_csa_reference, forward_sparse_reference

from tests.mark_utils import arg_mark

FROZEN_FORWARD_SIGNATURE = (
    "(q, *, ori_kv=None, cmp_kv=None, ori_sparse_indices=None, cmp_sparse_indices=None, ori_block_table=None, "
    "cmp_block_table=None, cu_seqlens_q=None, cu_seqlens_ori_kv=None, cu_seqlens_cmp_kv=None, seqused_q=None, "
    "seqused_ori_kv=None, seqused_cmp_kv=None, cmp_residual_kv=None, ori_topk_length=None, cmp_topk_length=None, "
    "sinks=None, metadata=None, softmax_scale=1.0, cmp_ratio=1, ori_mask_mode=0, cmp_mask_mode=0, ori_win_left=-1, "
    "ori_win_right=-1, layout_q='BSND', layout_kv='BSND', topk_value_mode=1, return_softmax_lse=False)")
FROZEN_GRAD_SIGNATURE = (
    "(q, dout, attn_out, softmax_lse, ori_kv=None, cmp_kv=None, ori_sparse_indices=None, cmp_sparse_indices=None, "
    "cu_seqlens_q=None, cu_seqlens_ori_kv=None, cu_seqlens_cmp_kv=None, seqused_q=None, seqused_ori_kv=None, "
    "seqused_cmp_kv=None, cmp_residual_kv=None, ori_topk_length=None, cmp_topk_length=None, sinks=None, "
    "metadata=None, softmax_scale=None, cmp_ratio=None, ori_mask_mode=0, cmp_mask_mode=0, ori_win_left=-1, "
    "ori_win_right=-1, layout_q='BSND', layout_kv='BSND')")
FROZEN_METADATA_SIGNATURE = (
    "(num_heads_q, num_heads_kv, head_dim, *, cu_seqlens_q=None, cu_seqlens_ori_kv=None, cu_seqlens_cmp_kv=None, "
    "seqused_q=None, seqused_ori_kv=None, seqused_cmp_kv=None, cmp_residual_kv=None, ori_topk_length=None, "
    "cmp_topk_length=None, batch_size=None, max_seqlen_q=None, max_seqlen_ori_kv=None, max_seqlen_cmp_kv=None, "
    "ori_topk=None, cmp_topk=None, cmp_ratio=None, ori_mask_mode=None, cmp_mask_mode=None, ori_win_left=None, "
    "ori_win_right=None, layout_q=None, layout_kv=None, has_ori_kv=None, has_cmp_kv=None)")

SCALE = 0.04419417
RTOL = 2e-2
ATOL = 2e-2
LSE_RTOL = 1e-5
LSE_ATOL = 1e-6
SINK_RTOL = 1e-4
SINK_ATOL = 1e-5


def _device():
    return int(os.environ.get("DEVICE_ID", "0"))


def _to64(tensor):
    return np.asarray(tensor.asnumpy(), dtype=np.float64)


def _bsnd_case(seed=11):
    """A legal BSND sparse TopK case: every index is valid and every count is the full K."""
    import msadapter as torch

    rng = np.random.default_rng(seed)
    batch, seq_q, seq_kv, num_heads, num_kv_heads, head_dim, topk = 1, 2, 64, 2, 1, 512, 16
    return {
        "q": torch.tensor(rng.standard_normal(
            (batch, seq_q, num_heads, head_dim)).astype(np.float32)).astype(torch.bfloat16),
        "kv": torch.tensor(rng.standard_normal(
            (batch, seq_kv, num_kv_heads, head_dim)).astype(np.float32)).astype(torch.bfloat16),
        "sinks": torch.tensor(rng.standard_normal(num_heads).astype(np.float32)),
        "indices": torch.tensor(rng.integers(0, seq_kv, (batch, seq_q, num_kv_heads, topk)).astype(np.int32)),
        "counts": torch.tensor(np.full((batch, seq_q, num_kv_heads), topk, dtype=np.int32)),
        "batch": batch, "seq_q": seq_q, "seq_kv": seq_kv,
        "num_heads": num_heads, "num_kv_heads": num_kv_heads, "head_dim": head_dim, "topk": topk,
    }


def _plan_bsnd(case):
    """Planner metadata for the BSND sparse recipe (same attributes as the attention call)."""
    from cann_ops_transformer import sparse_flash_mla_metadata

    return sparse_flash_mla_metadata(
        case["num_heads"], case["num_kv_heads"], case["head_dim"], ori_topk_length=case["counts"],
        batch_size=case["batch"], max_seqlen_q=case["seq_q"], max_seqlen_ori_kv=case["seq_kv"],
        ori_topk=case["topk"], cmp_topk=0, cmp_ratio=1, ori_mask_mode=0,
        layout_q="BSND", layout_kv="BSND", has_ori_kv=True, has_cmp_kv=False)


def _plan_bsnd_grad(case):
    """Backward-planner schedule for the same BSND sparse scenario."""
    from cann_ops_transformer import sparse_flash_mla_grad_metadata

    return sparse_flash_mla_grad_metadata(
        case["num_heads"], case["num_kv_heads"], case["head_dim"], ori_topk_length=case["counts"],
        batch_size=case["batch"], max_seqlen_q=case["seq_q"], max_seqlen_ori_kv=case["seq_kv"],
        ori_topk=case["topk"], ori_mask_mode=0,
        layout_q="BSND", layout_kv="BSND", has_ori_kv=True, has_cmp_kv=False)


def _run_bsnd_forward(case, metadata, return_lse):
    from cann_ops_transformer import sparse_flash_mla

    return sparse_flash_mla(
        case["q"], ori_kv=case["kv"], ori_sparse_indices=case["indices"], ori_topk_length=case["counts"],
        sinks=case["sinks"], metadata=metadata, softmax_scale=SCALE, cmp_ratio=1, ori_mask_mode=0,
        layout_q="BSND", layout_kv="BSND", return_softmax_lse=return_lse)


def _csa_case(seed=23):
    """The official CSA planner-example recipe: TND query, paged 128-token blocks, window 127/0.

    ``cmp_indices`` follows the upstream grad executor's ``get_cmp_topk`` sampling: for every
    query token the candidates are drawn WITHOUT replacement from the per-token visible
    compressed bound ``clamp(floor(max(0, s1 + ori_len - q_len + 1) / cmp_ratio), max=cmp_len)``
    (the ``cmp_mask_mode=3`` causal rule), with ``-1`` padding the unused tail slots.
    """
    import msadapter as torch

    rng = np.random.default_rng(seed)
    total_q, seq_kv, num_heads, num_kv_heads, head_dim = 10, 8192, 128, 1, 512
    cmp_ratio, cmp_topk, block = 4, 512, 128
    seq_cmp = seq_kv // cmp_ratio
    indices = np.full((total_q, num_kv_heads, cmp_topk), -1, dtype=np.int32)
    used_q, ori_len = total_q, seq_kv
    for s1 in range(used_q):
        limit = min(max((s1 + ori_len - used_q + 1) // cmp_ratio, 0), seq_cmp)
        count = min(cmp_topk, limit)
        for head in range(num_kv_heads):
            if count:
                indices[s1, head, :count] = rng.choice(limit, count, replace=False)
    return {
        "q": torch.tensor(rng.standard_normal(
            (total_q, num_heads, head_dim)).astype(np.float32)).astype(torch.bfloat16),
        "ori_kv": torch.tensor(rng.standard_normal(
            (seq_kv // block, block, num_kv_heads, head_dim)).astype(np.float32)).astype(torch.bfloat16),
        "cmp_kv": torch.tensor(rng.standard_normal(
            (seq_cmp // block, block, num_kv_heads, head_dim)).astype(np.float32)).astype(torch.bfloat16),
        "sinks": torch.tensor(rng.standard_normal(num_heads).astype(np.float32)),
        "cmp_indices": torch.tensor(indices),
        "ori_table": torch.tensor(np.arange(seq_kv // block, dtype=np.int32).reshape(1, -1)),
        "cmp_table": torch.tensor(np.arange(seq_cmp // block, dtype=np.int32).reshape(1, -1)),
        "cu_q": torch.tensor(np.array([0, total_q], dtype=np.int32)),
        "cu_ori": torch.tensor(np.array([0, seq_kv], dtype=np.int32)),
        "cu_cmp": torch.tensor(np.array([0, seq_cmp], dtype=np.int32)),
        "seqused_ori": torch.tensor(np.array([seq_kv], dtype=np.int32)),
        "seqused_cmp": torch.tensor(np.array([seq_cmp], dtype=np.int32)),
        "residual": torch.tensor(np.array([seq_kv % cmp_ratio], dtype=np.int32)),
        "total_q": total_q, "seq_kv": seq_kv, "seq_cmp": seq_cmp,
        "num_heads": num_heads, "num_kv_heads": num_kv_heads, "head_dim": head_dim,
        "cmp_ratio": cmp_ratio, "cmp_topk": cmp_topk,
    }


def _csa_fwd_kwargs(case, metadata):
    return dict(ori_kv=case["ori_kv"], cmp_kv=case["cmp_kv"], cmp_sparse_indices=case["cmp_indices"],
                ori_block_table=case["ori_table"], cmp_block_table=case["cmp_table"],
                cu_seqlens_q=case["cu_q"], seqused_ori_kv=case["seqused_ori"],
                seqused_cmp_kv=case["seqused_cmp"], cmp_residual_kv=case["residual"],
                sinks=case["sinks"], metadata=metadata, softmax_scale=SCALE,
                cmp_ratio=case["cmp_ratio"], ori_mask_mode=4, cmp_mask_mode=3,
                ori_win_left=127, ori_win_right=0, layout_q="TND", layout_kv="PA_BBND")


def _csa_grad_kwargs(case, metadata):
    """The grad scenario: same semantics on the dense TND views (paged KV has no backward)."""
    return dict(ori_kv=case["ori_kv"].reshape(case["seq_kv"], case["num_kv_heads"], case["head_dim"]),
                cmp_kv=case["cmp_kv"].reshape(case["seq_cmp"], case["num_kv_heads"], case["head_dim"]),
                cmp_sparse_indices=case["cmp_indices"], cu_seqlens_q=case["cu_q"],
                cu_seqlens_ori_kv=case["cu_ori"], cu_seqlens_cmp_kv=case["cu_cmp"],
                seqused_ori_kv=case["seqused_ori"], seqused_cmp_kv=case["seqused_cmp"],
                cmp_residual_kv=case["residual"], sinks=case["sinks"], metadata=metadata,
                softmax_scale=SCALE, cmp_ratio=case["cmp_ratio"], ori_mask_mode=4, cmp_mask_mode=3,
                ori_win_left=127, ori_win_right=0, layout_q="TND", layout_kv="TND")


def _assert_close(actual, expected, label, rtol=RTOL, atol=ATOL):
    np.testing.assert_allclose(_to64(actual), np.asarray(expected, dtype=np.float64),
                               rtol=rtol, atol=atol,
                               err_msg=f"{label} diverges from the float64 reference")


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_alias_and_signature():
    """
    Feature: cann_ops_transformer sparse MLA public contract.
    Description: Check the nested and top-level spellings and the exact frozen upstream signatures.
    Expectation: The same-tree spelling resolves to one function; the top-level aliases expose the
        four frozen upstream signatures; the pybind bridge exposes the four native entries.
    """
    import mindspore as ms
    from mindspore.msa_thirdparty._extension import load_extension
    from mindspore.msa_thirdparty import cann_ops_transformer
    from cann_ops_transformer.ops.attention.sparse_flash_mla import sparse_flash_mla as nested_entry

    assert callable(cann_ops_transformer.sparse_flash_mla)
    assert (str(inspect.signature(cann_ops_transformer.sparse_flash_mla))
            == str(inspect.signature(nested_entry)))
    assert str(inspect.signature(nested_entry)) == FROZEN_FORWARD_SIGNATURE
    grad_entry = cann_ops_transformer.sparse_flash_mla_grad
    assert str(inspect.signature(grad_entry)) == FROZEN_GRAD_SIGNATURE
    metadata_entry = cann_ops_transformer.sparse_flash_mla_metadata
    assert str(inspect.signature(metadata_entry)) == FROZEN_METADATA_SIGNATURE
    grad_metadata_entry = cann_ops_transformer.sparse_flash_mla_grad_metadata
    assert str(inspect.signature(grad_metadata_entry)) == FROZEN_METADATA_SIGNATURE
    assert nested_entry.OriMaskMode.NO_MASK == 0
    assert nested_entry.OriMaskMode.BAND == 4
    assert nested_entry.CmpMaskMode.RIGHT_DOWN_CAUSAL == 3
    assert nested_entry.TopkValueMode.LOGICAL_TOKEN == 1
    pybind = load_extension().cann_ops_transformer
    assert callable(pybind.sparse_flash_mla)
    assert callable(pybind.sparse_flash_mla_metadata)
    assert callable(pybind.sparse_flash_mla_grad)
    assert callable(pybind.sparse_flash_mla_grad_metadata)
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_rejects_invalid_arguments():
    """
    Feature: Documented pre-dispatch validation and native scenario gates.
    Description: Check the wrapper contract checks, which fire before any native launch, plus the
        native planner-pairing gate (the attention call requires planner metadata).
    Expectation: Contract violations raise the documented error types and messages.
    """
    import mindspore as ms
    import msadapter as torch
    from cann_ops_transformer import sparse_flash_mla, sparse_flash_mla_grad, sparse_flash_mla_metadata

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    case = _bsnd_case()
    metadata = _plan_bsnd(case)
    with pytest.raises(TypeError, match="ori_kv must be a Tensor or None"):
        sparse_flash_mla(case["q"], ori_kv="not-a-tensor")
    with pytest.raises(TypeError, match="layout_q must be a str"):
        sparse_flash_mla(case["q"], ori_kv=case["kv"], metadata=metadata, layout_q=1)
    with pytest.raises(TypeError, match="dout must be a Tensor or None"):
        sparse_flash_mla_grad(case["q"], "not-a-tensor", case["q"], case["q"])
    with pytest.raises(TypeError, match="positional argument"):
        sparse_flash_mla_metadata(case["num_heads"], case["num_kv_heads"], case["head_dim"], case["sinks"])
    with pytest.raises(ValueError, match="num_heads_q must be a positive integer"):
        sparse_flash_mla_metadata(0, case["num_kv_heads"], case["head_dim"])
    with pytest.raises(RuntimeError):
        # The native operator requires the planner-pairing workflow (metadata is mandatory).
        # The host-side check is deferred to the next stream sync, so the sync must happen
        # inside the raises block for the error to surface.
        sparse_flash_mla(case["q"], ori_kv=case["kv"], sinks=case["sinks"], softmax_scale=SCALE)
        case["q"].asnumpy()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_planner_metadata_bsnd():
    """
    Feature: The forward metadata planner entry on device.
    Description: Plan the BSND sparse schedule and check the kernel-required capacity, which the
        TU self-certifies against the installed kernel by probing candidate sizes (the
        ``ceil((9 * AIC + 8 * AIV) / 1024) * 1024`` formula over the kernel's own core-count
        resolution; the per-thread restricted counts of this build resolve differently, so the
        exact number is kernel-owned and asserted structurally instead of numerically).
    Expectation: A non-trivial int32 schedule whose size is 1024-aligned and within the probed
        capacity bound.
    """
    import mindspore as ms

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    case = _bsnd_case()
    metadata = _plan_bsnd(case)
    assert len(metadata.shape) == 1 and int(metadata.shape[0]) > 0
    assert int(metadata.shape[0]) % 1024 == 0, "the probed capacity must be 1024-aligned"
    assert int(metadata.shape[0]) <= 128 * 1024, "the probed capacity must stay under the probe bound"
    assert "int32" in str(metadata.dtype).lower()
    assert int(np.count_nonzero(metadata.asnumpy())) > 0


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_grad_metadata_schedule():
    """
    Feature: The backward metadata planner entry on device.
    Description: Plan the grad schedule for the BSND sparse scenario (the upstream fixed capacity).
    Expectation: The frozen int32 [1024] schedule with a non-trivial body.
    """
    import mindspore as ms

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    case = _bsnd_case()
    schedule = _plan_bsnd_grad(case)
    assert tuple(schedule.shape) == (1024,)
    assert int(np.count_nonzero(schedule.asnumpy())) > 0


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_forward_sparse_indices_bsnd():
    """
    Feature: Sparse TopK attention over the original KV cache.
    Description: Run the build-verified BSND sparse recipe with the LSE output and compare against
        the float64 sink-inclusive reference (selected rows only, sink mass excluded from P).
    Expectation: The attention output and the LSE match the reference within tolerance.
    """
    case = _bsnd_case()
    metadata = _plan_bsnd(case)
    attn, lse = _run_bsnd_forward(case, metadata, True)
    assert tuple(lse.shape) == (case["batch"], case["num_kv_heads"], case["seq_q"], case["num_heads"])
    ref_out, ref_lse = forward_sparse_reference(
        _to64(case["q"]), _to64(case["kv"]), case["indices"].asnumpy(), case["counts"].asnumpy(),
        _to64(case["sinks"]), SCALE)
    _assert_close(attn, ref_out, "attention output")
    _assert_close(lse, ref_lse, "softmax lse", rtol=LSE_RTOL, atol=LSE_ATOL)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_autograd_sparse_indices_bsnd():
    """
    Feature: First-order autograd through the sparse BSND forward.
    Description: Backpropagate ones through the attention output and compare q/kv/sinks gradients
        against the float64 executor-golden backward, which consumes the kernel's own forward
        artifacts exactly like the grad operator does; the autograd rule re-runs the grad_metadata
        planner and feeds the real forward LSE (both disclosed contract facts). The reference's
        forward artifacts come from an extra no-grad run of the same input tensors, which is
        value-identical to the internal forward of the autograd run (deterministic kernel).
    Expectation: The gradients match the reference within tolerance, and the user-facing LSE
        stays the empty placeholder when the caller did not request it.
    """
    import msadapter as torch

    case = _bsnd_case()
    metadata = _plan_bsnd(case)
    attn_ref, lse_ref = _run_bsnd_forward(case, metadata, True)
    q, kv, sinks = case["q"], case["kv"], case["sinks"]
    q.requires_grad_(True)
    kv.requires_grad_(True)
    sinks.requires_grad_(True)
    attn, lse = _run_bsnd_forward(case, metadata, False)
    assert lse.asnumpy().size == 0
    attn.backward(torch.ones_like(attn))
    dout = np.ones((case["batch"], case["seq_q"], case["num_heads"], case["head_dim"]))
    ref_dq, ref_dkv, ref_dsinks = backward_sparse_reference(
        dout, _to64(case["q"]), _to64(case["kv"]), case["indices"].asnumpy(), case["counts"].asnumpy(),
        _to64(case["sinks"]), SCALE, _to64(attn_ref), _to64(lse_ref))
    _assert_close(q.grad, ref_dq, "q gradient")
    _assert_close(kv.grad, ref_dkv, "kv gradient")
    _assert_close(sinks.grad, ref_dsinks, "sinks gradient", rtol=SINK_RTOL, atol=SINK_ATOL)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_autograd_lse_usage_paths():
    """
    Feature: The LSE-gradient gate distinguishes an unused LSE output from a real LSE gradient.
    Description: With the forward's real LSE materialized (``return_softmax_lse=True``), a
        backward that consumes only the attention output must pass -- with
        ``set_materialize_grads(False)`` the engine hands back ``None`` for the unused LSE output,
        whereas the framework's default zero-fill made the old numel check misclassify an
        attention-only backward as an LSE gradient. Differentiating through the LSE itself must
        still raise the documented rejection.
    Expectation: The attention-only backward completes; the LSE-consumption backward raises
        RuntimeError.
    """
    import msadapter as torch

    case = _bsnd_case()
    metadata = _plan_bsnd(case)
    q, kv, sinks = case["q"], case["kv"], case["sinks"]
    q.requires_grad_(True)
    kv.requires_grad_(True)
    sinks.requires_grad_(True)
    attn, _ = _run_bsnd_forward(case, metadata, True)
    attn.sum().backward()
    assert q.grad is not None
    q2 = case["q"]
    q2.requires_grad_(True)
    attn2, lse2 = _run_bsnd_forward(case, metadata, True)
    with pytest.raises(RuntimeError, match="softmax_lse"):
        (attn2.sum() + lse2.sum()).backward()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_grad_positional_binding_and_empty_lse_rejected():
    """
    Feature: The grad entry keeps the upstream positional signature and rejects the empty LSE
        placeholder.
    Description: The upstream ``sparse_flash_mla_grad(q, dout, attn_out, lse, ori_kv)`` call shape
        binds five positionals (the PR's keyword-only separator broke that binding); the wrapper
        also rejects the empty placeholder LSE with a ValueError before any native call, because
        the kernel consumes ``P = exp(qk - lse)`` and measured a ~38 relative q-gradient error from
        the placeholder, and validates the documented LSE shape family against the query layout.
    Expectation: Five positionals bind without TypeError; the empty placeholder raises ValueError;
        a wrong-shaped LSE raises ValueError.
    """
    import msadapter as torch
    from cann_ops_transformer import sparse_flash_mla_grad

    case = _bsnd_case()
    bound = inspect.signature(sparse_flash_mla_grad).bind(1, 2, 3, 4, 5)
    assert bound.arguments["ori_kv"] == 5
    empty_lse = torch.zeros((0,), dtype=torch.float32)
    with pytest.raises(ValueError, match="empty placeholder"):
        sparse_flash_mla_grad(case["q"], case["q"], case["q"], empty_lse, ori_kv=case["kv"])
    wrong_lse = torch.zeros((2, 3), dtype=torch.float32)
    with pytest.raises(ValueError, match="does not match"):
        sparse_flash_mla_grad(case["q"], case["q"], case["q"], wrong_lse, ori_kv=case["kv"])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_planner_pure_scalar_call():
    """
    Feature: The planner accepts a pure-scalar planning call (no tensor optionals).
    Description: BSND lengths may be given as scalars per the vendored planner contract; the
        capacity probe used to require a defined input tensor to borrow a device pointer from and
        raised before reaching the kernel. Run the documented scalar-only call.
    Expectation: The planner returns a non-trivial int32 schedule. NOTE: run this test in a fresh
        process (``pytest -k test_planner_pure_scalar_call``) to also cover the cold-start probe
        branch; in a full-suite run an earlier planner call has already cached the capacity.
    """
    import mindspore as ms
    from cann_ops_transformer import sparse_flash_mla_metadata

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    schedule = sparse_flash_mla_metadata(
        2, 1, 512, batch_size=1, max_seqlen_q=32, max_seqlen_ori_kv=64,
        has_ori_kv=True, has_cmp_kv=False, ori_mask_mode=4, cmp_mask_mode=3,
        ori_win_left=127, ori_win_right=0, layout_q="BSND", layout_kv="BSND")
    assert int(np.count_nonzero(schedule.asnumpy())) > 0


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_grad_entry_sparse_indices_bsnd():
    """
    Feature: The raw gradient operator on device.
    Description: Run the grad entry with a grad_metadata schedule and the kernel's own forward
        outputs, and check the documented output contract alongside the numerics: dq/dori_kv are
        empty_like copies, the absent cmp slots stay empty, and ``ori_softmax_l1_norm`` follows
        the sparse indices shape (``[B, S1, N2, K]``) while the cmp norm stays empty.
    Expectation: The gradients match the reference within tolerance and the output slots follow
        the upstream contract.
    """
    import msadapter as torch
    from cann_ops_transformer import sparse_flash_mla_grad

    case = _bsnd_case()
    metadata = _plan_bsnd(case)
    schedule = _plan_bsnd_grad(case)
    attn, lse = _run_bsnd_forward(case, metadata, True)
    dout = torch.ones_like(attn)
    dq, dori_kv, dcmp_kv, dsinks, l1_ori, l1_cmp = sparse_flash_mla_grad(
        case["q"], dout, attn, lse, ori_kv=case["kv"], ori_sparse_indices=case["indices"],
        ori_topk_length=case["counts"], sinks=case["sinks"], metadata=schedule, softmax_scale=SCALE,
        cmp_ratio=1, ori_mask_mode=0, layout_q="BSND", layout_kv="BSND")
    assert tuple(dq.shape) == tuple(case["q"].shape)
    assert tuple(dori_kv.shape) == tuple(case["kv"].shape)
    assert dcmp_kv.asnumpy().size == 0
    assert tuple(dsinks.shape) == (case["num_heads"],)
    assert tuple(l1_ori.shape) == (case["batch"], case["seq_q"], case["num_kv_heads"], case["topk"])
    assert l1_cmp.asnumpy().size == 0
    ref_dq, ref_dkv, ref_dsinks = backward_sparse_reference(
        np.ones((case["batch"], case["seq_q"], case["num_heads"], case["head_dim"])),
        _to64(case["q"]), _to64(case["kv"]), case["indices"].asnumpy(), case["counts"].asnumpy(),
        _to64(case["sinks"]), SCALE, _to64(attn), _to64(lse))
    _assert_close(dq, ref_dq, "dq")
    _assert_close(dori_kv, ref_dkv, "dori_kv")
    _assert_close(dsinks, ref_dsinks, "dsinks", rtol=SINK_RTOL, atol=SINK_ATOL)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_forward_csa_tnd_paged():
    """
    Feature: Compressed-sparse attention over a paged KV cache (CSA scenario).
    Description: Run the official planner-example recipe (TND query, PA_BBND paged caches,
        window 127/0, cmp_ratio=4 TopK=512 over the compressed cache, planner metadata) and
        compare against the float64 window-plus-compressed reference.
    Expectation: The attention output and the LSE match the reference within tolerance.
    """
    import mindspore as ms
    from cann_ops_transformer import sparse_flash_mla, sparse_flash_mla_metadata

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    case = _csa_case()
    metadata = sparse_flash_mla_metadata(
        case["num_heads"], case["num_kv_heads"], case["head_dim"], cu_seqlens_q=case["cu_q"],
        seqused_ori_kv=case["seqused_ori"], seqused_cmp_kv=case["seqused_cmp"],
        cmp_residual_kv=case["residual"], batch_size=1, max_seqlen_q=case["total_q"],
        max_seqlen_ori_kv=case["seq_kv"], max_seqlen_cmp_kv=case["seq_cmp"],
        ori_topk=0, cmp_topk=case["cmp_topk"], cmp_ratio=case["cmp_ratio"],
        ori_mask_mode=4, cmp_mask_mode=3, ori_win_left=127, ori_win_right=0,
        layout_q="TND", layout_kv="PA_BBND", has_ori_kv=True, has_cmp_kv=True)
    attn, lse = sparse_flash_mla(case["q"], **_csa_fwd_kwargs(case, metadata), return_softmax_lse=True)
    assert tuple(attn.shape) == (case["total_q"], case["num_heads"], case["head_dim"])
    assert tuple(lse.shape) == (case["num_kv_heads"], case["total_q"], case["num_heads"])
    ref_out, ref_lse = forward_csa_reference(
        _to64(case["q"]),
        _to64(case["ori_kv"]).reshape(case["seq_kv"], case["num_kv_heads"], case["head_dim"]),
        _to64(case["cmp_kv"]).reshape(case["seq_cmp"], case["num_kv_heads"], case["head_dim"]),
        [0, case["total_q"]], [0, case["seq_kv"]], [0, case["seq_cmp"]],
        [case["total_q"]], [case["seq_kv"]], [case["seq_cmp"]],
        127, 0, case["cmp_indices"].asnumpy(), _to64(case["sinks"]), SCALE,
        case["cmp_ratio"], case["residual"].asnumpy())
    _assert_close(attn, ref_out, "attention output")
    _assert_close(lse, ref_lse.reshape(1, case["total_q"], case["num_heads"]),
                  "softmax lse", rtol=LSE_RTOL, atol=LSE_ATOL)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_grad_csa_tnd_dense():
    """
    Feature: The CSA gradient on the dense TND views of the paged cache.
    Description: Run the grad entry on flattened views of the same paged pages with a
        grad_metadata schedule and the kernel's own forward artifacts; gradients scatter back
        into the visible window rows and the selected compressed rows, accumulating across query
        tokens. ``cmp_softmax_l1_norm`` follows the compressed indices shape while the original
        norm stays empty (the kernel emits no original-KV norm under TND layouts).
    Expectation: dq/dori_kv/dcmp_kv/dsinks match the reference within tolerance.
    """
    import mindspore as ms
    import msadapter as torch
    from cann_ops_transformer import sparse_flash_mla, sparse_flash_mla_grad, sparse_flash_mla_metadata
    from cann_ops_transformer import sparse_flash_mla_grad_metadata

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    case = _csa_case()
    metadata = sparse_flash_mla_metadata(
        case["num_heads"], case["num_kv_heads"], case["head_dim"], cu_seqlens_q=case["cu_q"],
        seqused_ori_kv=case["seqused_ori"], seqused_cmp_kv=case["seqused_cmp"],
        cmp_residual_kv=case["residual"], batch_size=1, max_seqlen_q=case["total_q"],
        max_seqlen_ori_kv=case["seq_kv"], max_seqlen_cmp_kv=case["seq_cmp"],
        ori_topk=0, cmp_topk=case["cmp_topk"], cmp_ratio=case["cmp_ratio"],
        ori_mask_mode=4, cmp_mask_mode=3, ori_win_left=127, ori_win_right=0,
        layout_q="TND", layout_kv="PA_BBND", has_ori_kv=True, has_cmp_kv=True)
    attn, lse = sparse_flash_mla(case["q"], **_csa_fwd_kwargs(case, metadata), return_softmax_lse=True)
    schedule = sparse_flash_mla_grad_metadata(
        case["num_heads"], case["num_kv_heads"], case["head_dim"], cu_seqlens_q=case["cu_q"],
        cu_seqlens_ori_kv=case["cu_ori"], cu_seqlens_cmp_kv=case["cu_cmp"],
        cmp_residual_kv=case["residual"], batch_size=1, max_seqlen_q=case["total_q"],
        max_seqlen_ori_kv=case["seq_kv"], max_seqlen_cmp_kv=case["seq_cmp"],
        ori_topk=0, cmp_topk=case["cmp_topk"], cmp_ratio=case["cmp_ratio"],
        ori_mask_mode=4, cmp_mask_mode=3, ori_win_left=127, ori_win_right=0,
        layout_q="TND", layout_kv="TND", has_ori_kv=True, has_cmp_kv=True)
    dout_np = np.ones((case["total_q"], case["num_heads"], case["head_dim"]))
    dq, dori_kv, dcmp_kv, dsinks, l1_ori, l1_cmp = sparse_flash_mla_grad(
        case["q"], torch.tensor(dout_np.astype(np.float32)).astype(attn.dtype), attn, lse,
        **_csa_grad_kwargs(case, schedule))
    assert tuple(dori_kv.shape) == (case["seq_kv"], case["num_kv_heads"], case["head_dim"])
    assert tuple(dcmp_kv.shape) == (case["seq_cmp"], case["num_kv_heads"], case["head_dim"])
    assert l1_ori.asnumpy().size == 0
    assert tuple(l1_cmp.shape) == tuple(case["cmp_indices"].shape)
    ref_dq, ref_dori, ref_dcmp, ref_dsinks = backward_csa_reference(
        dout_np, _to64(case["q"]),
        _to64(case["ori_kv"]).reshape(case["seq_kv"], case["num_kv_heads"], case["head_dim"]),
        _to64(case["cmp_kv"]).reshape(case["seq_cmp"], case["num_kv_heads"], case["head_dim"]),
        [0, case["total_q"]], [0, case["seq_kv"]], [0, case["seq_cmp"]],
        [case["total_q"]], [case["seq_kv"]], [case["seq_cmp"]],
        127, 0, case["cmp_indices"].asnumpy(), _to64(case["sinks"]), SCALE,
        _to64(attn), _to64(lse).reshape(case["total_q"], case["num_heads"]),
        case["cmp_ratio"], case["residual"].asnumpy())
    _assert_close(dq, ref_dq, "dq")
    _assert_close(dori_kv, ref_dori, "dori_kv")
    _assert_close(dcmp_kv, ref_dcmp, "dcmp_kv")
    _assert_close(dsinks, ref_dsinks, "dsinks", rtol=SINK_RTOL, atol=SINK_ATOL)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_paged_kv_has_no_backward():
    """
    Feature: The paged KV layouts have no backward (upstream grad contract).
    Description: The paged forward itself runs (test_forward_csa_tnd_paged), but the backward
        operators accept BSND/TND KV layouts only per the upstream
        ``sparse_flash_mla_grad_metadata_check.h`` (``layout_q == layout_kv``), so the autograd
        rule cannot serve the saved PA_BBND scenario.
    Expectation: Backpropagating through the paged forward raises a RuntimeError from the
        backward planner gate instead of silently returning gradients. The host-side gate is
        deferred to the next stream sync, so the sync happens inside the raises block.
    """
    import mindspore as ms
    import msadapter as torch
    from cann_ops_transformer import sparse_flash_mla, sparse_flash_mla_metadata

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    case = _csa_case()
    metadata = sparse_flash_mla_metadata(
        case["num_heads"], case["num_kv_heads"], case["head_dim"], cu_seqlens_q=case["cu_q"],
        seqused_ori_kv=case["seqused_ori"], seqused_cmp_kv=case["seqused_cmp"],
        cmp_residual_kv=case["residual"], batch_size=1, max_seqlen_q=case["total_q"],
        max_seqlen_ori_kv=case["seq_kv"], max_seqlen_cmp_kv=case["seq_cmp"],
        ori_topk=0, cmp_topk=case["cmp_topk"], cmp_ratio=case["cmp_ratio"],
        ori_mask_mode=4, cmp_mask_mode=3, ori_win_left=127, ori_win_right=0,
        layout_q="TND", layout_kv="PA_BBND", has_ori_kv=True, has_cmp_kv=True)
    q = case["q"]
    q.requires_grad_(True)
    attn, _ = sparse_flash_mla(q, **_csa_fwd_kwargs(case, metadata))
    # Synchronize the forward first so a delayed forward-stage failure cannot be mistaken for the
    # targeted backward gate error (review item: failure attribution).
    attn.asnumpy()
    with pytest.raises(RuntimeError):
        attn.backward(torch.ones_like(attn))
        q.asnumpy()
