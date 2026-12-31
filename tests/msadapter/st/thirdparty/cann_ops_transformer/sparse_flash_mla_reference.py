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
"""Float64 documented-semantics reference for the sparse_flash_mla operator family.

Derived from the upstream ATK executor golden logic
(``executor_aclnnSparseFlashMla{,Grad}.py``): the sink-inclusive softmax keeps one
probability entry per attention sink, ``P = exp(qk_scaled - lse)`` runs over the selected KV
rows only, ``lse = log(sum_k(exp(qk_scaled - m)) + exp(sink - m)) + m`` with
``m = max(max_k(qk_scaled), sink)``, and the attention output never receives a sink value.

Two documented recipes are covered:

- sparse TopK selection over the original KV cache (``ori_mask_mode=0`` with
  ``ori_sparse_indices``/``ori_topk_length``): each query token attends to the selected rows,
  columns at or after the valid count and entries outside ``[0, seq_len)`` are dropped, and a
  token without any legal row keeps ``lse = sinks`` with a zero output row.
- the CSA scenario (``ori_mask_mode=4`` sliding window plus ``cmp_mask_mode=3`` TopK over the
  compressed KV cache): the visible original-KV window ends one row after the diagonal-aligned
  token plus ``next_token`` and starts ``pre_token`` rows earlier, and the selected compressed
  rows are appended after the window rows (``topk_value_mode=1``, ``-1`` terminates the list).

The backward mirrors the executor's ``tsoftmax_grad``: ``P = exp(qk_scaled - lse)``,
``dp = dO @ V^T`` without scale, ``sgrad = P * (dp - sum_d(dO * out))``, ``dq = (sgrad @ V) *
scale``, ``dkv = (sgrad^T @ q) * scale + P^T @ dO`` (second term without scale) and
``dsinks = -sum_{token, k} P * dp * exp(sink - lse)``. ``attn_out`` and ``softmax_lse`` are
consumed exactly as the grad operator receives them (they are documented grad inputs), so the
reference measures the gradient math against the same forward artifacts the kernel saw.
``num_heads_kv == 1`` (the Ascend 950/960 DSv4 constraint) is assumed, matching the executor's
golden walk.

Float64 host math, diagnostics only.
"""
import numpy as np


def tsoftmax(scores, sinks):
    """Sink-inclusive softmax of one query token's scaled scores (executor ``tsoftmax``).

    ``scores`` is ``[N1, K]`` (scaled qk), ``sinks`` is ``[N1]``. Returns the KV-row
    probabilities ``[N1, K]`` (the sink mass is excluded, so ``P`` rows sum below one) and the
    log-sum-exp ``[N1]`` including the sink entry.
    """
    row_max = np.maximum(scores.max(axis=-1, keepdims=True), np.asarray(sinks)[:, None])
    exp_kv = np.exp(scores - row_max)
    sum_kv = exp_kv.sum(axis=-1, keepdims=True) + np.exp(np.asarray(sinks)[:, None] - row_max)
    return exp_kv / sum_kv, np.squeeze(np.log(sum_kv) + row_max, axis=-1)


def _selected_columns(indices_row, valid_length, seq_len):
    """Legal KV columns for one query token (executor ``_ori_cols``)."""
    actual = min(max(int(valid_length), 0), int(indices_row.shape[-1]), int(seq_len))
    return [int(column) for column in indices_row[:actual] if 0 <= int(column) < seq_len]


def _compressed_spans(indices_row, seq_len, threshold=None):
    """Selected compressed-row spans for one query token (executor ``gather_cmp_kv`` walk).

    ``threshold`` is the per-query-token visible compressed-token upper bound of
    ``cmp_mask_mode=3``: blocks starting at or after it are dropped, the first block crossing it
    is truncated to it, and ``-1`` terminates the list. ``sparse_block_size`` is 1 throughout
    this reference. Returns a list of ``(begin, end)`` spans with ``end <= min(begin + 1,
    seq_len, threshold)``.
    """
    spans = []
    for sparse_id in indices_row:
        sparse_id = int(sparse_id)
        if sparse_id == -1:
            break
        end = sparse_id + 1 if sparse_id + 1 <= seq_len else seq_len
        if threshold is not None:
            if sparse_id >= threshold:
                continue
            end = min(end, threshold)
        if end > sparse_id:
            spans.append((sparse_id, end))
    return spans


def _compressed_rows(indices_row, seq_len, threshold=None):
    """Flat selected compressed rows (the concatenation of :func:`_compressed_spans`)."""
    rows = []
    for begin, end in _compressed_spans(indices_row, seq_len, threshold):
        rows.extend(range(begin, end))
    return [row for row in rows if 0 <= row < seq_len]


def _cmp_threshold(used_q, s1, used_cmp, cmp_ratio, cmp_residual, batch):
    """Per-token visible compressed-token bound of ``cmp_mask_mode=3`` (upstream ``gather_cmp_kv``).

    ``restored = used_cmp * cmp_ratio + cmp_residual`` undoes the compression, the causal
    boundary is ``(restored - used_q + s1 + 1) / cmp_ratio`` in original tokens and the result is
    clamped to ``[0, used_cmp]`` -- mirroring the upstream executor's ``get_cmp_topk`` sampling
    bound and the golden walk's ``threshold``.
    """
    residual = 0
    if cmp_residual is not None:
        residual = int(np.asarray(cmp_residual).reshape(-1)[batch])
    restored = int(used_cmp) * int(cmp_ratio) + residual
    threshold = (restored - int(used_q) + int(s1) + 1) // int(cmp_ratio)
    return min(max(threshold, 0), int(used_cmp))


def forward_sparse_reference(q, kv, indices, topk_length, sinks, scale):
    """ORI-scene forward: sparse TopK rows of the original KV cache.

    ``q`` is ``[B, S1, N1, D]``, ``kv`` is ``[B, S2, 1, D]``, ``indices`` is
    ``[B, S1, 1, K]`` int32 and ``topk_length`` is ``[B, S1, 1]`` int32. Returns the output
    ``[B, S1, N1, D]`` and the LSE ``[B, 1, S1, N1]``.
    """
    q64 = np.asarray(q, dtype=np.float64)
    kv64 = np.asarray(kv, dtype=np.float64)
    idx = np.asarray(indices)
    counts = np.asarray(topk_length)
    sinks64 = np.asarray(sinks, dtype=np.float64)
    batch, seq_q, num_heads, _ = q64.shape
    seq_kv = kv64.shape[1]
    out = np.zeros_like(q64)
    lse = np.zeros((batch, 1, seq_q, num_heads), dtype=np.float64)
    for b in range(batch):
        for token in range(seq_q):
            columns = _selected_columns(idx[b, token, 0], counts[b, token, 0], seq_kv)
            if not columns:
                # The kernel skips the row; per the executor the LSE falls back to the sinks.
                lse[b, 0, token] = sinks64
                continue
            kv_rows = kv64[b, columns, 0, :]
            prob, lse_row = tsoftmax(q64[b, token] @ kv_rows.T * scale, sinks64)
            out[b, token] = prob @ kv_rows
            lse[b, 0, token] = lse_row
    return out, lse


def backward_sparse_reference(dout, q, kv, indices, topk_length, sinks, scale, attn_out, lse):
    """ORI-scene backward (executor ``backward``). Returns ``(dq, dkv, dsinks)``.

    ``attn_out`` is ``[B, S1, N1, D]`` and ``lse`` is ``[B, 1, S1, N1]``, the operator's own
    forward outputs; ``dout`` matches ``attn_out``.
    """
    q64 = np.asarray(q, dtype=np.float64)
    kv64 = np.asarray(kv, dtype=np.float64)
    d_out = np.asarray(dout, dtype=np.float64)
    o64 = np.asarray(attn_out, dtype=np.float64)
    lse64 = np.asarray(lse, dtype=np.float64)
    idx = np.asarray(indices)
    counts = np.asarray(topk_length)
    sinks64 = np.asarray(sinks, dtype=np.float64)
    batch, seq_q, num_heads, head_dim = q64.shape
    seq_kv = kv64.shape[1]
    dq = np.zeros_like(q64)
    dkv = np.zeros_like(kv64)
    dsinks = np.zeros(num_heads, dtype=np.float64)
    for b in range(batch):
        for token in range(seq_q):
            columns = _selected_columns(idx[b, token, 0], counts[b, token, 0], seq_kv)
            if not columns:
                continue
            kv_rows = kv64[b, columns, 0, :]
            qk = q64[b, token] @ kv_rows.T * scale
            prob = np.exp(qk - lse64[b, 0, token, :, None])
            dp = d_out[b, token] @ kv_rows.T
            d_row = (d_out[b, token] * o64[b, token]).sum(axis=-1, keepdims=True)
            sgrad = prob * (dp - d_row)
            dq[b, token] = (sgrad @ kv_rows) * scale
            contribution = sgrad.T @ q64[b, token] * scale + prob.T @ d_out[b, token]
            for position, column in enumerate(columns):
                dkv[b, column, 0, :] += contribution[position]
            sink_prob = np.exp(sinks64[:, None] - lse64[b, 0, token, :, None])
            dsinks += -(prob * dp * sink_prob).sum(axis=-1)
    return dq, dkv, dsinks


def _tnd_batch(cu_ends, token):
    """Batch owning the flat TND token index (executor ``get_tnd_idx``)."""
    batch = 0
    while token >= int(cu_ends[batch]):
        batch += 1
    return batch


def _ori_window(token, used_q, used_kv, pre_token, next_token):
    """Visible original-KV row range of one query token (executor ``selectKV`` window branch)."""
    diag_offset = used_kv - used_q
    start = max(0, token - pre_token + diag_offset)
    end = min(used_kv, token + next_token + 1 + diag_offset)
    return start, max(end, 0)


def forward_csa_reference(q, ori_kv, cmp_kv, cu_q, cu_ori, cu_cmp, used_q, used_ori, used_cmp,
                          pre_token, next_token, cmp_indices, sinks, scale, cmp_ratio=1,
                          cmp_residual=None):
    """CSA-scene forward: sliding-window original KV plus TopK compressed KV.

    ``q`` is ``[T1, N1, D]``, the dense KV views are ``[T2, 1, D]``/``[T3, 1, D]`` (paged caches
    flatten to these), the cumulative arrays are ``[B+1]`` int, the used lengths are per-batch
    and ``cmp_indices`` is ``[T1, 1, K]`` int32. ``cmp_ratio``/``cmp_residual`` carry the
    compression scenario and drive the per-token compressed visibility bound. Returns the output
    ``[T1, N1, D]`` and the LSE ``[T1, N1]``.
    """
    q64 = np.asarray(q, dtype=np.float64)
    ori64 = np.asarray(ori_kv, dtype=np.float64)
    cmp64 = np.asarray(cmp_kv, dtype=np.float64)
    idx = np.asarray(cmp_indices)
    sinks64 = np.asarray(sinks, dtype=np.float64)
    total_q, num_heads, head_dim = q64.shape
    out = np.zeros((total_q, num_heads, head_dim), dtype=np.float64)
    lse = np.zeros((total_q, num_heads), dtype=np.float64)
    cu_ends = np.asarray(cu_q)[1:]
    for token in range(total_q):
        batch = _tnd_batch(cu_ends, token)
        s1 = token - int(cu_ends[batch - 1]) if batch else token
        used_s1 = int(used_q[batch])
        if s1 >= used_s1:
            continue
        s2_start = int(np.asarray(cu_ori)[batch])
        s3_start = int(np.asarray(cu_cmp)[batch])
        cur_s2 = int(used_ori[batch])
        cur_s3 = int(used_cmp[batch])
        start, end = _ori_window(s1, used_s1, cur_s2, pre_token, next_token)
        window_rows = ori64[s2_start + start:s2_start + end, 0, :]
        threshold = _cmp_threshold(used_s1, s1, cur_s3, cmp_ratio, cmp_residual, batch)
        compressed = _compressed_rows(idx[token, 0], cur_s3, threshold)
        cmp_rows = (cmp64[s3_start + np.asarray(compressed, dtype=np.int64), 0, :]
                    if compressed else np.zeros((0, head_dim), dtype=np.float64))
        kv_rows = (np.concatenate([window_rows, cmp_rows], axis=0)
                   if cmp_rows.shape[0] else window_rows)
        if kv_rows.shape[0] == 0:
            lse[token] = sinks64
            continue
        prob, lse_row = tsoftmax(q64[token] @ kv_rows.T * scale, sinks64)
        out[token] = prob @ kv_rows
        lse[token] = lse_row
    return out, lse


def backward_csa_reference(dout, q, ori_kv, cmp_kv, cu_q, cu_ori, cu_cmp, used_q, used_ori,
                           used_cmp, pre_token, next_token, cmp_indices, sinks, scale, attn_out,
                           lse, cmp_ratio=1, cmp_residual=None):
    """CSA-scene backward (executor ``backward``). Returns ``(dq, dori_kv, dcmp_kv, dsinks)``.

    ``attn_out`` is ``[T1, N1, D]`` and ``lse`` is ``[T1, N1]``, the operator's own forward
    outputs; ``dout`` matches ``attn_out``. The gradient rows scatter back into the visible
    window and the selected compressed rows, accumulating across query tokens; the compressed
    scatter follows exactly the spans the forward consumed (per-token threshold included).
    """
    q64 = np.asarray(q, dtype=np.float64)
    ori64 = np.asarray(ori_kv, dtype=np.float64)
    cmp64 = np.asarray(cmp_kv, dtype=np.float64)
    d_out = np.asarray(dout, dtype=np.float64)
    o64 = np.asarray(attn_out, dtype=np.float64)
    lse64 = np.asarray(lse, dtype=np.float64)
    idx = np.asarray(cmp_indices)
    sinks64 = np.asarray(sinks, dtype=np.float64)
    total_q, num_heads, head_dim = q64.shape
    dq = np.zeros_like(q64)
    dori = np.zeros_like(ori64)
    dcmp = np.zeros_like(cmp64)
    dsinks = np.zeros(num_heads, dtype=np.float64)
    cu_ends = np.asarray(cu_q)[1:]
    for token in range(total_q):
        batch = _tnd_batch(cu_ends, token)
        s1 = token - int(cu_ends[batch - 1]) if batch else token
        used_s1 = int(used_q[batch])
        if s1 >= used_s1:
            continue
        s2_start = int(np.asarray(cu_ori)[batch])
        s3_start = int(np.asarray(cu_cmp)[batch])
        cur_s2 = int(used_ori[batch])
        cur_s3 = int(used_cmp[batch])
        start, end = _ori_window(s1, used_s1, cur_s2, pre_token, next_token)
        window_rows = ori64[s2_start + start:s2_start + end, 0, :]
        threshold = _cmp_threshold(used_s1, s1, cur_s3, cmp_ratio, cmp_residual, batch)
        spans = _compressed_spans(idx[token, 0], cur_s3, threshold)
        cmp_row_count = sum(end - begin for begin, end in spans)
        cmp_rows = (cmp64[s3_start + np.concatenate(
            [np.arange(begin, end) for begin, end in spans]).astype(np.int64), 0, :]
                    if cmp_row_count else np.zeros((0, head_dim), dtype=np.float64))
        kv_rows = (np.concatenate([window_rows, cmp_rows], axis=0)
                   if cmp_rows.shape[0] else window_rows)
        if kv_rows.shape[0] == 0:
            continue
        qk = q64[token] @ kv_rows.T * scale
        prob = np.exp(qk - lse64[token, :, None])
        dp = d_out[token] @ kv_rows.T
        d_row = (d_out[token] * o64[token]).sum(axis=-1, keepdims=True)
        sgrad = prob * (dp - d_row)
        dq[token] = (sgrad @ kv_rows) * scale
        dkv = sgrad.T @ q64[token] * scale + prob.T @ d_out[token]
        ori_len = end - start
        if ori_len > 0:
            dori[s2_start + start:s2_start + end, 0, :] += dkv[:ori_len]
        compressed_part = dkv[ori_len:]
        cursor = 0
        for begin, span_end in spans:
            span = span_end - begin
            dcmp[s3_start + begin:s3_start + span_end, 0, :] += \
                compressed_part[cursor:cursor + span]
            cursor += span
        sink_prob = np.exp(sinks64[:, None] - lse64[token, :, None])
        dsinks += -(prob * dp * sink_prob).sum(axis=-1)
    return dq, dori, dcmp, dsinks
