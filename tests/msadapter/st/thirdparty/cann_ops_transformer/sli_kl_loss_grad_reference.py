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
"""Documented-semantics reference for sparse_lightning_indexer_kl_loss_grad.

Ported from the upstream cann_ops_transformer pytest harness
(``attention/sparse_lightning_indexer_kl_loss_grad/tests/pytest/
test_sparse_lightning_indexer_kl_loss_grad.py`` at ops-transformer 3f3d1a667) with torch replaced
by numpy; the math is unchanged. The reference recomputes, per batch in float32:

1. the main-attention sparse softmax along head average (the ``attn_softmax_l1_norm`` target
   distribution the fused backward operator consumes),
2. the indexer-branch ``S -> ReLU -> W -> softmax`` schedule (the ``softmax_out`` output),
3. the documented gradients ``dI = y * Z - p`` chained into ``dw``, ``dq`` and the scatter-added
   ``dk``.
"""
import math

import numpy as np


def trunc_div(numerator, denominator):
    if numerator >= 0:
        return numerator // denominator
    return -((-numerator) // denominator)


def valid_k_count(local_q_idx, kv_len, q_len, cmp_ratio, cmp_residual_k=0):
    if cmp_ratio != 0:
        pre_compress_k_len = kv_len * cmp_ratio + cmp_residual_k
        numerator = pre_compress_k_len - q_len + local_q_idx + 1
        return trunc_div(numerator, cmp_ratio)
    return max(kv_len - q_len + local_q_idx + 1, 0)


def make_invalid_mask(q_len, kv_len, topk, cmp_ratio, cmp_residual_k=0):
    mask = np.zeros((q_len, topk), dtype=bool)
    for q_idx in range(q_len):
        real_k = valid_k_count(q_idx, kv_len, q_len, cmp_ratio, cmp_residual_k)
        real_k = max(0, min(real_k, topk))
        if real_k < topk:
            mask[q_idx, real_k:] = True
    return mask


def softmax(x, axis=-1):
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / np.sum(exponent, axis=axis, keepdims=True)


def make_sparse_indices(q_lens, kv_lens, topk, cmp_ratio, cmp_residuals, seed=20260101):
    total_q = sum(q_lens)
    sparse_indices = np.full((total_q, 1, topk), -1, dtype=np.int32)
    rng = np.random.default_rng(seed)
    q_start = 0
    for q_len, kv_len, cmp_residual_k in zip(q_lens, kv_lens, cmp_residuals):
        for local_q_idx in range(q_len):
            real_k = valid_k_count(local_q_idx, kv_len, q_len, cmp_ratio, cmp_residual_k)
            if real_k <= 0:
                continue
            used_k = min(real_k, topk)
            sparse_indices[q_start + local_q_idx, 0, :used_k] = rng.permutation(real_k)[:used_k]
        q_start += q_len
    return sparse_indices


def make_inputs(q_lens, kv_lens, n_query_index=64, n_key=1, d_index=128, topk=512, cmp_ratio=4,
                cmp_residuals=(0,), seed=20260102):
    """Random fp16 indexer inputs and fp32 weights for the given variable-length TND case."""
    total_q = sum(q_lens)
    total_kv = sum(kv_lens)
    rng = np.random.default_rng(seed)
    return {
        "q": rng.standard_normal((total_q, n_query_index, d_index)).astype(np.float16),
        "k": rng.standard_normal((total_kv, n_key, d_index)).astype(np.float16),
        "w": (rng.random((total_q, n_query_index)) * (0.1 / 6.0)).astype(np.float32),
        "sparse_indices": make_sparse_indices(q_lens, kv_lens, topk, cmp_ratio, cmp_residuals),
    }


def kl_loss_grad_reference(q, k, w, sparse_indices, q_lens, kv_lens, cmp_ratio, cmp_residuals=(0,),
                           attn_l1_scale=1.0, main_scale=None, dtype_internal=np.float32,
                           input_dtype=np.float16):
    """Full documented-semantics reference: target distribution, softmax_out and the three gradients.

    ``q``/``k`` are the indexer-branch tensors (the fused operator's inputs); the reference derives
    the main-attention target distribution from them the same way the upstream pytest harness does
    (``q @ k^T * main_scale -> softmax -> head average``) because the KL loss compares the indexer
    schedule against that target.
    """
    if main_scale is None:
        main_scale = 1.0 / math.sqrt(q.shape[-1])
    total_q, n_query_index, d_index = q.shape
    total_kv, n_key, _ = k.shape
    topk = sparse_indices.shape[-1]
    group_index = n_query_index // n_key
    dt = dtype_internal
    in_dt = input_dtype

    attn_softmax_l1_norm = np.zeros((total_q, n_key, topk), dtype=dt)
    softmax_out = np.zeros((total_q, n_key, topk), dtype=dt)
    d_query_index = np.zeros((total_q, n_query_index, d_index), dtype=dt)
    d_key_index = np.zeros((total_kv, n_key, d_index), dtype=dt)
    d_weights = np.zeros((total_q, n_query_index), dtype=dt)

    q_start = 0
    kv_start = 0
    for b_idx, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
        q_end = q_start + q_len
        kv_end = kv_start + kv_len
        cmp_residual_k = cmp_residuals[b_idx]

        q_b = q[q_start:q_end].astype(dt)
        k_b = k[kv_start:kv_end].astype(dt)
        w_b = w[q_start:q_end].astype(dt)
        sparse_b = sparse_indices[q_start:q_end].astype(np.int64)

        invalid_row = (sparse_b == -1).all(axis=-1)
        sparse = sparse_b.reshape(q_len, topk)
        valid = (sparse >= 0) & (sparse < kv_len)
        safe_id = np.clip(sparse, 0, kv_len - 1)
        invalid_topk_mask = make_invalid_mask(q_len, kv_len, topk, cmp_ratio, cmp_residual_k)

        k_main = k_b.reshape(kv_len, d_index)
        k_topk = np.where(valid.reshape(q_len, topk, 1), k_main[safe_id], 0.0)
        # Main-attention target distribution: head-averaged sparse softmax, not L1 normalized.
        qk = np.einsum("thd,tsd->ths", q_b, k_topk) * main_scale
        qk = np.where(invalid_topk_mask.reshape(q_len, 1, topk), -np.inf, qk)
        p_full = softmax(qk, axis=-1)
        p = p_full.reshape(q_len, n_key, group_index, topk).sum(axis=2) / group_index
        p = np.where(invalid_topk_mask.reshape(q_len, 1, topk), 0.0, p)
        p = np.where(invalid_row.reshape(q_len, 1, 1), 0.0, p)
        if attn_l1_scale != 1.0:
            p = p * attn_l1_scale

        # Indexer schedule: S -> ReLU -> W-reduce -> softmax.
        k_index_topk = k_topk
        s_logits = np.einsum("thd,tsd->ths", q_b, k_index_topk)
        relu_s = np.maximum(s_logits, 0.0)
        s_weighted = relu_s * w_b.reshape(q_len, n_query_index, 1)
        s_reduce = s_weighted.reshape(q_len, n_key, group_index, topk).sum(axis=2)
        s_reduce = np.where(invalid_topk_mask.reshape(q_len, 1, topk), -np.inf, s_reduce)
        s_softmax = softmax(s_reduce, axis=-1)
        s_softmax = np.where(invalid_topk_mask.reshape(q_len, 1, topk), 0.0, s_softmax)
        s_softmax = np.where(invalid_row.reshape(q_len, 1, 1), 0.0, s_softmax)

        p_reduce = p.sum(axis=-1, keepdims=True)
        ds_reduce = s_softmax * p_reduce - p
        ds_sq = ds_reduce.reshape(q_len, topk)

        dw = np.einsum("tjs,ts->tj", relu_s, ds_sq)
        dw = np.where(invalid_row, 0.0, dw)

        d_s_logits = ds_sq.reshape(q_len, 1, topk) * w_b.reshape(q_len, n_query_index, 1) * \
            (relu_s > 0).astype(dt)
        # The upstream reference truncates the logit gradient through the input dtype.
        d_s_logits_lp = d_s_logits.astype(in_dt).astype(dt)

        dqi = np.einsum("tjs,tsd->tjd", d_s_logits_lp, k_index_topk)
        dqi = np.where(invalid_row.reshape(q_len, 1, 1), 0.0, dqi)

        dki_gather = np.einsum("tjs,tjd->tsd", d_s_logits_lp, q_b)
        dki_gather = np.where(invalid_row.reshape(q_len, 1, 1), 0.0, dki_gather)
        dki_gather = dki_gather * valid.reshape(q_len, topk, 1)

        dki_per_batch = np.zeros((kv_len, d_index), dtype=dt)
        np.add.at(dki_per_batch, safe_id.reshape(-1), dki_gather.reshape(-1, d_index))

        attn_softmax_l1_norm[q_start:q_end] = p
        softmax_out[q_start:q_end] = s_softmax
        d_query_index[q_start:q_end] = dqi
        d_key_index[kv_start:kv_end, 0, :] = dki_per_batch
        d_weights[q_start:q_end] = dw
        q_start = q_end
        kv_start = kv_end

    return {
        "attn_softmax_l1_norm": attn_softmax_l1_norm,
        "d_query_index": d_query_index,
        "d_key_index": d_key_index,
        "d_weights": d_weights,
        "softmax_out": softmax_out,
    }


def relative_error(actual, expected, diff_thd):
    """Upstream relative-difference metric: raw abs diff below the threshold, relative above."""
    abs_diff = np.abs(actual - expected)
    base = np.maximum(np.abs(actual), np.abs(expected))
    min_base = (1.0 / (1 << 14)) / diff_thd
    return np.where(abs_diff < diff_thd, abs_diff, abs_diff / (np.maximum(base, min_base) + 1e-9))


def compare_tensors(name, actual, expected, diff_thd=0.005, pct_thd=0.005, max_diff_thd=0.1):
    actual_flat = actual.astype(np.float32).reshape(-1)
    expected_flat = expected.astype(np.float32).reshape(-1)
    if actual_flat.size != expected_flat.size:
        return {"name": name, "result": "failed", "pct": 0.0, "max_error": float("inf")}
    rel = relative_error(actual_flat, expected_flat, diff_thd)
    errors = rel[rel > diff_thd]
    pct = (actual_flat.size - errors.size) / max(actual_flat.size, 1) * 100.0
    max_error = float(errors.max()) if errors.size else 0.0
    ok = pct >= (1 - pct_thd) * 100.0 and max_error < max_diff_thd
    return {"name": name, "result": "success" if ok else "failed", "pct": pct, "max_error": max_error}
