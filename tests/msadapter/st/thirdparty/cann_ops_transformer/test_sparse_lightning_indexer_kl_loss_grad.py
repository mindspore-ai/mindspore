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
"""MSAdapter-side public contract and on-device accuracy for the sparse lightning indexer
KL-loss grad operator family.

Chip scope: the vendored upstream product table marks SparseLightningIndexerKLLossGrad and
SparseLightningIndexerKLLossGradMetadata supported on Ascend 950PR/950DT, Atlas A3 and Atlas A2,
and this CANN build's opapi library exports both aclnn entries, so the suite runs on-device.

Recipe (mirrors the upstream pytest harness): variable-length ``TND`` inputs, ``N2 = 1``,
``mask_mode=3`` (rightDownCausal), ``cmp_ratio=4`` with ``cmp_residual_k`` set per batch, planner
metadata pre-computed with the same attributes, int32 ``cu_seqlens_q/k``. The numeric gate is the
numpy port of the upstream pytest reference (``sli_kl_loss_grad_reference.py``) with the upstream
relative-difference acceptance (99.5% of elements within the threshold).
"""
import inspect
import os

import numpy as np
import pytest

from sli_kl_loss_grad_reference import compare_tensors, kl_loss_grad_reference, make_inputs
from tests.mark_utils import arg_mark

FROZEN_GRAD_SIGNATURE = ("(q, k, w, sparse_indices, attn_softmax_l1_norm, *, cu_seqlens_q=None, cu_seqlens_k=None, "
                         "seqused_q=None, seqused_k=None, cmp_residual_k=None, metadata=None, layout_q='TND', "
                         "layout_k='TND', mask_mode=3, cmp_ratio=1)")
FROZEN_METADATA_SIGNATURE = ("(num_heads_q, num_heads_k, head_dim, *, cu_seqlens_q=None, cu_seqlens_k=None, "
                             "seqused_q=None, seqused_k=None, cmp_residual_k=None, batch_size=None, "
                             "max_seqlen_q=None, max_seqlen_k=None, topk=None, layout_q=None, layout_k=None, "
                             "mask_mode=None, cmp_ratio=None)")

N_QUERY_INDEX = 64
N_KEY = 1
D_INDEX = 128
TOPK = 512
CMP_RATIO = 4


def _device():
    return int(os.environ.get("DEVICE_ID", "0"))


def _setup(q_lens, kv_lens, seed=20260102):
    """Build the inputs, the reference target/gradient set and the device tensors for one case.

    The planner recipe provides all five optional tensors for real: on this CANN build the AICPU
    planner reads its batch from the first provided input, a shape-[0] placeholder yields an empty
    schedule (totalNum=0) and a nullptr descriptor aborts the AICPU kernel, so every optional is
    materialized (``seqused_q``/``seqused_k`` carry the real per-batch lengths alongside the TND
    cumulative offsets). See the PIN json for the full disclosure.
    """
    import mindspore as ms

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    import msadapter as torch
    from cann_ops_transformer import sparse_lightning_indexer_kl_loss_grad_metadata

    cmp_residuals = tuple(0 for _ in q_lens)
    inputs = make_inputs(q_lens, kv_lens, N_QUERY_INDEX, N_KEY, D_INDEX, TOPK, CMP_RATIO, cmp_residuals, seed=seed)
    ref = kl_loss_grad_reference(inputs["q"], inputs["k"], inputs["w"], inputs["sparse_indices"], q_lens, kv_lens,
                                 CMP_RATIO, cmp_residuals, attn_l1_scale=0.39)
    cu_q = torch.tensor(np.array([0] + list(np.cumsum(q_lens)), dtype=np.int32))
    cu_k = torch.tensor(np.array([0] + list(np.cumsum(kv_lens)), dtype=np.int32))
    seq_q = torch.tensor(np.array(q_lens, dtype=np.int32))
    seq_k = torch.tensor(np.array(kv_lens, dtype=np.int32))
    residual = torch.tensor(np.array(cmp_residuals, dtype=np.int32))
    metadata = sparse_lightning_indexer_kl_loss_grad_metadata(
        N_QUERY_INDEX, N_KEY, D_INDEX, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, seqused_q=seq_q, seqused_k=seq_k,
        cmp_residual_k=residual, batch_size=len(q_lens), max_seqlen_q=max(q_lens), max_seqlen_k=max(kv_lens),
        topk=TOPK, layout_q="TND", layout_k="TND", mask_mode=3, cmp_ratio=CMP_RATIO)
    case = {
        "q": torch.tensor(inputs["q"]), "k": torch.tensor(inputs["k"]),
        "w": torch.tensor(inputs["w"]), "sparse_indices": torch.tensor(inputs["sparse_indices"]),
        "l1_norm": torch.tensor(ref["attn_softmax_l1_norm"].astype(np.float32)),
        "cu_q": cu_q, "cu_k": cu_k, "seq_q": seq_q, "seq_k": seq_k, "residual": residual,
        "metadata": metadata, "q_lens": q_lens, "kv_lens": kv_lens,
    }
    return case, ref


def _run_grad(case):
    from cann_ops_transformer import sparse_lightning_indexer_kl_loss_grad

    return sparse_lightning_indexer_kl_loss_grad(
        case["q"], case["k"], case["w"], case["sparse_indices"], case["l1_norm"], cu_seqlens_q=case["cu_q"],
        cu_seqlens_k=case["cu_k"], seqused_q=case["seq_q"], seqused_k=case["seq_k"], cmp_residual_k=case["residual"],
        metadata=case["metadata"], layout_q="TND", layout_k="TND", mask_mode=3, cmp_ratio=CMP_RATIO)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_alias_and_signature():
    """
    Feature: cann_ops_transformer sparse lightning indexer KL-loss grad public contract.
    Description: Check the nested and top-level spellings and the exact frozen upstream signatures.
    Expectation: The same-tree spelling resolves to one function; the top-level alias exposes the
        frozen upstream signature; the pybind bridge exposes the two native entries.
    """
    import mindspore as ms
    from mindspore.msa_thirdparty._extension import load_extension
    from mindspore.msa_thirdparty import cann_ops_transformer
    from cann_ops_transformer.ops.attention.sparse_lightning_indexer_kl_loss_grad import (
        sparse_lightning_indexer_kl_loss_grad as nested_entry)

    assert callable(cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad)
    assert callable(cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad_metadata)
    assert (str(inspect.signature(cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad))
            == str(inspect.signature(nested_entry)))
    assert str(inspect.signature(nested_entry)) == FROZEN_GRAD_SIGNATURE
    metadata_entry = cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad_metadata
    assert str(inspect.signature(metadata_entry)) == FROZEN_METADATA_SIGNATURE
    pybind = load_extension().cann_ops_transformer
    assert callable(pybind.sparse_lightning_indexer_kl_loss_grad)
    assert callable(pybind.sparse_lightning_indexer_kl_loss_grad_metadata)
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

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    import msadapter as torch
    from cann_ops_transformer import sparse_lightning_indexer_kl_loss_grad
    from cann_ops_transformer import sparse_lightning_indexer_kl_loss_grad_metadata

    case, _ = _setup([16], [4])
    with pytest.raises(TypeError, match="k must be a Tensor or None"):
        sparse_lightning_indexer_kl_loss_grad(case["q"], "not-a-tensor", case["w"], case["sparse_indices"],
                                              case["l1_norm"])
    with pytest.raises(TypeError, match="sparse_indices must be a Tensor or None"):
        sparse_lightning_indexer_kl_loss_grad(case["q"], case["k"], case["w"], 1, case["l1_norm"])
    with pytest.raises(TypeError, match="layout_q must be a str"):
        sparse_lightning_indexer_kl_loss_grad(case["q"], case["k"], case["w"], case["sparse_indices"],
                                              case["l1_norm"], layout_q=1)
    with pytest.raises(TypeError, match="positional argument"):
        sparse_lightning_indexer_kl_loss_grad(case["q"], case["k"], case["w"], case["sparse_indices"],
                                              case["l1_norm"], case["cu_q"])
    with pytest.raises(TypeError, match="positional argument"):
        sparse_lightning_indexer_kl_loss_grad_metadata(N_QUERY_INDEX, N_KEY, D_INDEX, case["cu_q"])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_metadata_schedule():
    """
    Feature: The metadata planner entry on device.
    Description: Plan the backward schedule for the build-verified configuration and check the
        documented Ascend 950 series field layout plus the frozen int32 [64] capacity.
    Expectation: The planner returns the frozen int32 [64] tensor whose word 0 equals the total
        packed query rows and whose used-core word is a positive core count.
    """
    case, _ = _setup([24, 16], [8, 4])
    metadata = case["metadata"]
    words = metadata.asnumpy()
    assert tuple(metadata.shape) == (64,)
    total_rows = sum(case["q_lens"])
    assert int(words[0]) == total_rows, f"metadata totalNum {int(words[0])} != packed rows {total_rows}"
    used_core = int(words[4])
    assert used_core >= 1, f"metadata usedCoreNum {words[:6].tolist()} is not a positive core count"


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_grad_numeric_single_batch():
    """
    Feature: On-device KL-loss backward numerics for a single-batch case.
    Description: Run the documented backward recipe (TND, N2=1, mask_mode=3, cmp_ratio=4, planner
        metadata) on the upstream tiny case and compare dq/dk/dw/softmax_out against the numpy port
        of the upstream pytest reference with the upstream relative-difference acceptance.
    Expectation: All four outputs pass the upstream acceptance (99.5% of elements within the
        relative threshold, max relative error bounded).
    """
    case, ref = _setup([16], [4], seed=20260103)
    dq, dk, dw, softmax_out = _run_grad(case)
    checks = [
        compare_tensors("d_query_index", dq.asnumpy(), ref["d_query_index"]),
        compare_tensors("d_key_index", dk.asnumpy(), ref["d_key_index"]),
        compare_tensors("d_weights", dw.asnumpy(), ref["d_weights"], diff_thd=0.05, pct_thd=0.05),
        compare_tensors("softmax_out", softmax_out.asnumpy(), ref["softmax_out"]),
    ]
    failed = [item for item in checks if item["result"] != "success"]
    assert not failed, f"numeric gate failed: {failed}"


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_grad_numeric_multi_batch():
    """
    Feature: On-device KL-loss backward numerics for a variable-length multi-batch case.
    Description: Three batches with unaligned lengths share one packed TND run; the scatter-add
        into dk and the per-batch cmp_residual handling are both exercised.
    Expectation: All four outputs pass the upstream acceptance.
    """
    case, ref = _setup([128, 16, 8], [32, 4, 2], seed=20260104)
    dq, dk, dw, softmax_out = _run_grad(case)
    checks = [
        compare_tensors("d_query_index", dq.asnumpy(), ref["d_query_index"]),
        compare_tensors("d_key_index", dk.asnumpy(), ref["d_key_index"]),
        compare_tensors("d_weights", dw.asnumpy(), ref["d_weights"], diff_thd=0.05, pct_thd=0.05),
        compare_tensors("softmax_out", softmax_out.asnumpy(), ref["softmax_out"]),
    ]
    failed = [item for item in checks if item["result"] != "success"]
    assert not failed, f"numeric gate failed: {failed}"
