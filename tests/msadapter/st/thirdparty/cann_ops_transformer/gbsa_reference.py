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
"""Float64 documented-semantics reference for the generic block-sparse attention pair.

Derived from the vendored upstream aclnn contract (``aclnnGenericBlockSparseAttention{,Grad}.md``)
and the upstream ATK executor's non-quantized golden logic (``layout_sparse_pattern=4``, TND
layouts, dense KV, ``block_x=1``): per query token the selected KV blocks come from
``sparse_block_idx`` truncated by ``sparse_block_count``, invalid entries are ``-1``, the causal
window ends at ``history + t + 1``, and query heads inside one GQA group share the pattern.

Float64 host math, diagnostics only. Empty attention rows (no selected KV block intersects the
visibility window) keep the kernel's padding semantics: output 0 and LSE = float32 lowest.
"""
import numpy as np

LOWEST_FP32 = float(np.finfo(np.float32).min)


def _visible_end(kv_len, history, q_token, mask_mode):
    """Causal visibility ends at history + t + 1; non-causal sees the whole sequence."""
    return kv_len if mask_mode == 0 else history + q_token + 1


def _selected_ranges(idx_row, count_value, visible_end, kv_len, block_y, residual_block_mode):
    """Resolve one query token's KV token ranges, skipping invalid and fully-masked blocks."""
    valid_topk = min(max(int(count_value), 0), len(idx_row))
    logical_ids = [int(item) for item in idx_row[:valid_topk] if int(item) >= 0]
    if residual_block_mode == 1 and visible_end % block_y != 0:
        residual_id = visible_end // block_y
        if residual_id not in logical_ids:
            logical_ids.append(residual_id)
    ranges = []
    for logical_id in logical_ids:
        begin = logical_id * block_y
        end = min(begin + block_y, kv_len, visible_end)
        if end > begin:
            ranges.append((begin, end))
    return ranges


def _plan(q, k, v, cu_q, cu_kv, idx, cnt, block_shape, mask_mode, residual_block_mode):
    """Expand the sparse plan into per-(kv_head, q_token) gathered K/V records.

    Each record carries ``(b, kv_begin, kv_h, global_q, head_begin, ranges, k_tokens,
    v_tokens)`` so forward and backward walk exactly the same plan.
    """
    block_x, block_y = int(block_shape[0]), int(block_shape[1])
    if block_x != 1:
        raise ValueError("the documented reference currently requires block_shape[0] == 1")
    kv_heads = int(idx.shape[0])
    group_size = q.shape[1] // kv_heads
    idx64 = np.asarray(idx)
    cnt64 = np.asarray(cnt)
    records = []
    for b in range(len(cu_q) - 1):
        q_begin = int(cu_q[b])
        q_len = int(cu_q[b + 1]) - q_begin
        kv_begin = int(cu_kv[b])
        kv_len = int(cu_kv[b + 1]) - kv_begin
        if q_len == 0 or kv_len == 0 or (mask_mode == 1 and kv_len < q_len):
            continue
        history = kv_len - q_len
        for q_token in range(q_len):
            global_q = q_begin + q_token
            visible = _visible_end(kv_len, history, q_token, mask_mode)
            for kv_h in range(kv_heads):
                ranges = _selected_ranges(idx64[kv_h, global_q], cnt64[kv_h, global_q], visible, kv_len, block_y,
                                          residual_block_mode)
                k_tokens = (np.concatenate([k[kv_begin + begin:kv_begin + end, kv_h, :] for begin, end in ranges],
                                           axis=0) if ranges else np.zeros((0, k.shape[2]), dtype=np.float64))
                v_tokens = (np.concatenate([v[kv_begin + begin:kv_begin + end, kv_h, :] for begin, end in ranges],
                                           axis=0) if ranges else np.zeros((0, v.shape[2]), dtype=np.float64))
                records.append((b, kv_begin, kv_h, global_q, kv_h * group_size, ranges, k_tokens, v_tokens))
    return records


def forward_reference(q, k, v, cu_q, cu_kv, idx, cnt, block_shape, scale, mask_mode=1, residual_block_mode=0):
    """Return (out, lse) in float64: out [T, N, D], lse [T, N] with FP32-lowest padding."""
    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    total_q, num_heads, head_dim = q64.shape
    group_size = num_heads // int(np.asarray(idx).shape[0])
    out = np.zeros((total_q, num_heads, head_dim), dtype=np.float64)
    lse = np.full((total_q, num_heads), LOWEST_FP32, dtype=np.float64)
    records = _plan(q64, k64, v64, cu_q, cu_kv, idx, cnt, block_shape, mask_mode, residual_block_mode)
    for _, _, kv_h, global_q, head_begin, _, k_tokens, v_tokens in records:
        if k_tokens.shape[0] == 0:
            continue
        q_group = q64[global_q, head_begin:head_begin + group_size, :]
        scores = (q_group @ k_tokens.T) * scale
        row_max = scores.max(axis=-1, keepdims=True)
        weights = np.exp(scores - row_max)
        row_sum = weights.sum(axis=-1, keepdims=True)
        out[global_q, head_begin:head_begin + group_size, :] = (weights / row_sum) @ v_tokens
        lse[global_q, head_begin:head_begin + group_size] = np.squeeze(np.log(row_sum) + row_max, axis=-1)
    return out, lse


def backward_reference(dout, q, k, v, cu_q, cu_kv, idx, cnt, block_shape, scale, out, mask_mode=1,
                       residual_block_mode=0):
    """Return (dq, dk, dv) in float64 from the standard softmax-attention backward.

    ``out`` must be the forward reference output: the shared reduction term
    ``D = rowsum(dO * O)`` is part of the analytic gradient, and an O from a different
    math backend would corrupt it.
    """
    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    d_out = np.asarray(dout, dtype=np.float64)
    o64 = np.asarray(out, dtype=np.float64)
    dq = np.zeros_like(q64)
    dk = np.zeros_like(k64)
    dv = np.zeros_like(v64)
    group_size = q64.shape[1] // int(np.asarray(idx).shape[0])
    records = _plan(q64, k64, v64, cu_q, cu_kv, idx, cnt, block_shape, mask_mode, residual_block_mode)
    for _, kv_begin, kv_h, global_q, head_begin, ranges, k_tokens, v_tokens in records:
        if not ranges:
            continue
        q_group = q64[global_q, head_begin:head_begin + group_size, :]
        d_o_group = d_out[global_q, head_begin:head_begin + group_size, :]
        o_group = o64[global_q, head_begin:head_begin + group_size, :]
        scores = (q_group @ k_tokens.T) * scale
        row_max = scores.max(axis=-1, keepdims=True)
        weights = np.exp(scores - row_max)
        weights = weights / weights.sum(axis=-1, keepdims=True)
        d_scores = (d_o_group @ v_tokens.T - np.sum(d_o_group * o_group, axis=-1, keepdims=True)) * weights
        dq[global_q, head_begin:head_begin + group_size, :] = (d_scores @ k_tokens) * scale
        d_v_tokens = weights.T @ d_o_group
        offset = 0
        for begin, end in ranges:
            # ``offset`` heads the gathered-row window of this block; the slice end must
            # advance by the block width on top of it, or every block after the first
            # reads a wrong (and often inverted) range.
            width = end - begin
            dk_slice = (d_scores[:, offset:offset + width].T @ q_group) * scale
            dk[kv_begin + begin:kv_begin + end, kv_h, :] += dk_slice
            dv[kv_begin + begin:kv_begin + end, kv_h, :] += d_v_tokens[offset:offset + width]
            offset += width
    return dq, dk, dv
