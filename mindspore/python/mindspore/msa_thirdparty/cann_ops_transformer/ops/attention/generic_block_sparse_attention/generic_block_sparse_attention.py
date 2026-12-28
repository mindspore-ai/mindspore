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
"""MindSpore bridge for the native CANN GenericBlockSparseAttention operator."""

from enum import IntEnum

from mindspore import msadapter as torch

_QUANT_NO_QUANT = 0
_QUANT_FP4_CX = 4
_QUANT_Q_FP8_KV_FP4 = 8

_OUT_DTYPES = ("float16", "bfloat16")


class MaskMode(IntEnum):
    """``mask_mode`` values, frozen to the aclnn ``maskType`` enumeration."""

    NO_MASK = 0
    CAUSAL = 1
    WINDOW = 2
    UNION = 3


class QuantMode(IntEnum):
    """``quant_mode`` values, frozen to the aclnn ``quantType`` enumeration."""

    NO_QUANT = 0
    FP8_E4M3_STATIC_PER_GROUP = 1
    FP8_E4M3_DYNAMIC_MX = 2
    FP4_E2M1_DYNAMIC_OCP = 3
    FP4_E2M1_DYNAMIC_CX = 4
    FP8_E4M3_STATIC_CAST_P = 5
    MXFP8_E4M3_PER_CHANNEL_V = 6
    INT8_FULL_QUANT = 7  # A2/A3: dtype=int8, all four scales supplied by the caller.
    Q_FP8_PER_TENSOR_KV_FP4_PER_TOKEN_PER_GROUP = 8


class ResidualBlockMode(IntEnum):
    """``residual_block_mode`` values, frozen to the aclnn ``residualBlockMode`` enumeration."""

    # 尾块是否参与计算由sparseBlockIdx确定
    MARKED_BY_SPARSE_BLK_IDX = 0
    # 不完整的尾块一定参与计算，但不包含在sparseBlockIdx中
    INCOMPLETE_BLK_KEPT_BUT_NOT_IN_SPARSE_BLK_IDX = 1


def _extension():
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().cann_ops_transformer


def _defined_tensor(value, name):
    """Reject non-tensor inputs early; ``None`` stays a legitimate absent optional."""
    if value is None:
        return None
    if not hasattr(value, "asnumpy"):
        raise TypeError(f"{name} must be a Tensor or None, got {type(value).__name__}")
    return value


def _check_block_shape(value):
    """The aclnn contract takes exactly two positive integers as [block_x, block_y]."""
    if isinstance(value, torch.Tensor) or not hasattr(value, "__len__") or len(value) != 2:
        raise ValueError("block_shape is required and must be [block_x, block_y]")
    for item in value:
        if not isinstance(item, int) or isinstance(item, bool) or item <= 0:
            raise ValueError(f"block_shape entries must be positive integers, but got {value!r}")
    return [int(item) for item in value]


def _check_layout(value, name):
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _check_quant_requirements(q, k, v, quant_mode, q_dequant_scale, k_dequant_scale, v_dequant_scale):
    """Mirror the upstream bridge's cross-parameter quantization checks."""
    if quant_mode == _QUANT_Q_FP8_KV_FP4:
        if k.dtype != v.dtype:
            raise ValueError("quant_mode=8 requires K and V to have the same dtype")
        if k_dequant_scale is None or v_dequant_scale is None:
            raise ValueError("quant_mode=8 requires k_dequant_scale and v_dequant_scale")
    if quant_mode == _QUANT_FP4_CX:
        for name, scale in (("q_dequant_scale", q_dequant_scale), ("k_dequant_scale", k_dequant_scale),
                            ("v_dequant_scale", v_dequant_scale)):
            if scale is None:
                raise ValueError(f"quant_mode=4 requires {name}")


def _resolve_out_dtype_name(attention_out_dtype, quant_mode):
    """Resolve the requested output dtype to the lowercase name consumed by the bridge.

    ``None`` only resolves on the non-quantized path (the native layer falls back to the
    query dtype there); quantized paths must name FP16 or BF16 explicitly.
    """
    if attention_out_dtype is None:
        if quant_mode != _QUANT_NO_QUANT:
            raise ValueError("attention_out_dtype must be specified when quant_mode != NO_QUANT")
        return None
    name = repr(attention_out_dtype).rsplit(".", maxsplit=1)[-1]
    if name not in _OUT_DTYPES:
        raise TypeError(f"attention_out_dtype must be float16 or bfloat16, but got {attention_out_dtype}")
    return name


# Reverse mode uses forward(ctx, ...) and backward. Overriding setup_context would change the calling convention.
class _GenericBlockSparseAttention(torch.autograd.Function):  # pylint: disable=abstract-method
    """Connect the sparse attention forward to its first-order gradient operator."""

    @staticmethod
    def forward(ctx, q, k, v, sparse_block_idx, sparse_block_count, block_shape, metadata, attn_mask,
                q_dequant_scale, k_dequant_scale, v_dequant_scale, p_quant_scale, cu_seqlens_q, cu_seqlens_kv,
                seqused_q, seqused_kv, block_table, layout_q, layout_kv, layout_sparse_pattern, softmax_scale,
                mask_mode, quant_mode, dst_type_max, softmax_precision, win_left, win_right, return_softmax_lse,
                residual_block_mode, is_consistent_topk, attention_out_dtype):
        """Run the forward kernel and save everything the gradient operator consumes."""
        attn, lse = _extension().generic_block_sparse_attention(
            q, k, v, sparse_block_idx, sparse_block_count, block_shape, metadata, attn_mask, q_dequant_scale,
            k_dequant_scale, v_dequant_scale, p_quant_scale, cu_seqlens_q, cu_seqlens_kv, seqused_q, seqused_kv,
            block_table, layout_q, layout_kv, layout_sparse_pattern, softmax_scale, mask_mode, quant_mode,
            dst_type_max, softmax_precision, win_left, win_right, return_softmax_lse, residual_block_mode,
            is_consistent_topk, attention_out_dtype)
        ctx.save_for_backward(q, k, v, sparse_block_idx, sparse_block_count, attn, lse)
        ctx._gbsa_backward = (block_shape, metadata, attn_mask, cu_seqlens_q, cu_seqlens_kv, seqused_q, seqused_kv,
                              layout_q, layout_kv, layout_sparse_pattern, softmax_scale, mask_mode,
                              softmax_precision, win_left, win_right, residual_block_mode, is_consistent_topk)
        return attn, lse

    @staticmethod
    def backward(ctx, grad_attn, grad_lse):
        """Return a gradient for each forward argument, in the public argument order."""
        # The adapter engine hands back a zero-shaped tensor (not None) for an unused output.
        if grad_lse is not None and grad_lse.numel() > 0:
            raise RuntimeError("generic_block_sparse_attention: gradients through softmax_lse are not supported")
        q, k, v, sparse_block_idx, sparse_block_count, attn, lse = ctx.saved_tensors
        (block_shape, metadata, attn_mask, cu_seqlens_q, cu_seqlens_kv, seqused_q, seqused_kv, layout_q, layout_kv,
         layout_sparse_pattern, softmax_scale, mask_mode, softmax_precision, win_left, win_right,
         residual_block_mode, is_consistent_topk) = ctx._gbsa_backward
        dq, dk, dv = _extension().generic_block_sparse_attention_grad(
            q, k, v, grad_attn, attn, lse, sparse_block_idx, sparse_block_count, metadata, attn_mask, cu_seqlens_q,
            cu_seqlens_kv, seqused_q, seqused_kv, block_shape, layout_q, layout_kv, layout_sparse_pattern,
            softmax_scale, mask_mode, softmax_precision, win_left, win_right, residual_block_mode, is_consistent_topk)
        return (dq, dk, dv) + (None,) * 28


def generic_block_sparse_attention(q, k, v, sparse_block_idx, sparse_block_count, block_shape, *,
                                   metadata=None, attn_mask=None, q_dequant_scale=None, k_dequant_scale=None,
                                   v_dequant_scale=None, p_quant_scale=None, cu_seqlens_q=None, cu_seqlens_kv=None,
                                   seqused_q=None, seqused_kv=None, block_table=None, layout_q="TND",
                                   layout_kv="PA_BBND", layout_sparse_pattern=4, softmax_scale=0.0, mask_mode=1,
                                   quant_mode=0, dst_type_max=0.0, softmax_precision=1, win_left=-1, win_right=-1,
                                   return_softmax_lse=False, residual_block_mode=0, is_consistent_topk=False,
                                   attention_out_dtype=None):
    r"""Compute the generic block-sparse attention on Ascend.

    The operator gathers, for every query token, the key/value blocks selected by
    ``sparse_block_idx`` and runs scaled dot-product attention over the gathered tokens
    only. ``sparse_block_count`` gives the number of selected blocks per query token;
    invalid entries inside ``sparse_block_idx`` are filled with ``-1`` and skipped.

    Args:
        q (Tensor): Query, float16 or bfloat16 for the non-quantized path. Supported
            layouts: ``TND`` ``[T, N, D]``, ``BSND`` ``[B, S, N, D]`` and ``BNSD``
            ``[B, N, S, D]``.
        k (Tensor): Key. Same layout family as ``q``; ``TND`` / ``BSND`` / ``BNSD``
            dense storage or ``PA_BBND`` / ``PA_BNBD`` paged KV cache.
        v (Tensor): Value. Shape follows ``k``.
        sparse_block_idx (Tensor): int32 selected KV-block indices per query token.
            With ``layout_sparse_pattern=4`` (the only value currently supported by the
            native operator): ``[num_kv_heads, total_q_blocks, max_kv_block_count]``;
            query heads inside one GQA group share the pattern. Invalid entries are ``-1``.
        sparse_block_count (Tensor): int32 selected-block counts, shaped
            ``[num_kv_heads, total_q_blocks]``.
        block_shape (sequence[int]): sparse block size ``[block_x, block_y]``; non-union
            cases use ``[1, block_y]``.

    Keyword Args:
        metadata (Tensor, optional): pre-computed scheduler metadata from
            ``generic_block_sparse_attention_metadata``. When ``None`` the native
            operator schedules internally per call. Default: ``None``.
        attn_mask (Tensor, optional): extra mask; ``mask_mode=3`` (union) requires an
            int32/bool exact mask. Default: ``None``.
        q_dequant_scale (Tensor, optional): Q dequant scale, required by
            ``quant_mode=4``. Default: ``None``.
        k_dequant_scale (Tensor, optional): K dequant scale, required by
            ``quant_mode=4`` and ``quant_mode=8``. Default: ``None``.
        v_dequant_scale (Tensor, optional): V dequant scale, required by
            ``quant_mode=4`` and ``quant_mode=8``. Default: ``None``.
        p_quant_scale (Tensor, optional): P quant scale. Default: ``None``.
        cu_seqlens_q (Tensor, optional): int32 ``[B+1]`` packed query offsets; required
            by ``TND``. Default: ``None``.
        cu_seqlens_kv (Tensor, optional): int32 ``[B+1]`` packed key offsets; required
            by ``TND`` keys. Default: ``None``.
        seqused_q (Tensor, optional): int32 ``[B]`` real query lengths. Default: ``None``.
        seqused_kv (Tensor, optional): int32 ``[B]`` real key lengths. Default: ``None``.
        block_table (Tensor, optional): int32 paged-KV block table; required when
            ``layout_kv`` is ``PA_BBND`` or ``PA_BNBD``. Default: ``None``.
        layout_q (str, optional): ``"TND"``, ``"BSND"`` or ``"BNSD"``. Default: ``"TND"``.
        layout_kv (str, optional): ``"TND"``, ``"BSND"``, ``"BNSD"``, ``"PA_BBND"`` or
            ``"PA_BNBD"``. Default: ``"PA_BBND"``.
        layout_sparse_pattern (int, optional): sparse tensor layout selector; the native
            operator currently only accepts ``4``. Default: ``4``.
        softmax_scale (float, optional): attention scale; ``0.0`` uses
            :math:`1/\sqrt{D}`. Default: ``0.0``.
        mask_mode (Union[int, MaskMode], optional): ``0`` non-causal, ``1`` causal,
            ``2`` window, ``3`` union. Default: ``MaskMode.CAUSAL``.
        quant_mode (Union[int, QuantMode], optional): quantization selector, ``0`` to
            ``8``. Default: ``QuantMode.NO_QUANT``.
        dst_type_max (float, optional): P cast clamp used by ``quant_mode=4``;
            ``0.0`` selects the default. Default: ``0.0``.
        softmax_precision (int, optional): ``0`` keeps FP32 softmax scores, ``1`` rounds
            them to the output dtype. Default: ``1``.
        win_left (int, optional): window left size for ``mask_mode=2``. Default: ``-1``.
        win_right (int, optional): window right size for ``mask_mode=2``. Default: ``-1``.
        return_softmax_lse (bool, optional): also return the FP32 log-sum-exp tensor.
            Default: ``False``.
        residual_block_mode (Union[int, ResidualBlockMode], optional): how the trailing
            incomplete KV block participates. Default:
            ``ResidualBlockMode.MARKED_BY_SPARSE_BLK_IDX``.
        is_consistent_topk (bool, optional): keep the retained top-k count consistent
            across query heads. Default: ``False``.
        attention_out_dtype (dtype, optional): output dtype, ``mindspore.float16`` or
            ``mindspore.bfloat16``; required for every ``quant_mode`` other than ``0``,
            and unused otherwise. Default: ``None``.

    Returns:
        tuple[Tensor, Tensor], the attention output and the softmax log-sum-exp.
        The output follows ``q``'s shape and (unless ``attention_out_dtype`` says
        otherwise) dtype. When ``return_softmax_lse`` is ``False`` the LSE tensor is
        empty.

    Raises:
        TypeError: If a non-tensor is passed where a Tensor (or ``None``) is required,
            or ``attention_out_dtype`` is outside float16/bfloat16.
        ValueError: If ``block_shape`` is malformed, or the quantization configuration
            is incomplete (``quant_mode=4`` without the three dequant scales, or
            ``quant_mode=8`` with mismatched K/V dtypes or missing K/V scales), or
            ``attention_out_dtype`` is missing on a quantized path.
        RuntimeError: If the shared bridge or the installed CANN operator is
            unavailable, or the native operator rejects chip-specific constraints
            (layout combination, ``D`` range, quantization matrix, and so on).

    Note:
        Ascend PyNative supports first-order gradients: the output carries an autograd
        rule backed by ``generic_block_sparse_attention_grad``. With gradients disabled
        or all inputs frozen, only the forward kernel runs. Gradients through the
        returned ``softmax_lse`` are not supported.
        Supported products: Ascend 950PR/950DT series, Atlas A3 and Atlas A2 series per
        the upstream product table. The quantized paths, layout combinations, head
        dimension ranges, top-k limits and block size ranges are chip-dependent; those
        gates are owned by the native operator, not re-implemented here.
        The operator ships with the CANN built-in ops-transformer component; a Python
        wrapping wheel alone does not supply the kernel. The shared MSAdapter bridge is
        prebuilt with MindSpore and loaded on first use; it is not a complete MindSpore
        wheel build.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import numpy as np
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> from cann_ops_transformer import generic_block_sparse_attention
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> t_q, t_kv, n, d, j = 32, 32, 2, 64, 4
        >>> cu = torch.tensor(np.array([0, t_q], dtype=np.int32))
        >>> q = torch.randn((t_q, n, d), dtype=torch.float16)
        >>> k = torch.randn((t_kv, n, d), dtype=torch.float16)
        >>> v = torch.randn((t_kv, n, d), dtype=torch.float16)
        >>> idx = torch.full((n, t_q, j), -1, dtype=torch.int32)
        >>> cnt = torch.zeros((n, t_q), dtype=torch.int32)
        >>> attn, lse = generic_block_sparse_attention(q, k, v, idx, cnt, [1, 16],
        ...     cu_seqlens_q=cu, cu_seqlens_kv=cu, layout_kv="TND",
        ...     softmax_scale=d ** -0.5, mask_mode=1)
        >>> print(tuple(attn.shape))
        (32, 2, 64)
    """
    tensors = (_defined_tensor(q, "q"), _defined_tensor(k, "k"), _defined_tensor(v, "v"),
               _defined_tensor(sparse_block_idx, "sparse_block_idx"),
               _defined_tensor(sparse_block_count, "sparse_block_count"))
    optional = tuple(_defined_tensor(value, name) for name, value in
                     (("metadata", metadata), ("attn_mask", attn_mask), ("q_dequant_scale", q_dequant_scale),
                      ("k_dequant_scale", k_dequant_scale), ("v_dequant_scale", v_dequant_scale),
                      ("p_quant_scale", p_quant_scale), ("cu_seqlens_q", cu_seqlens_q),
                      ("cu_seqlens_kv", cu_seqlens_kv), ("seqused_q", seqused_q), ("seqused_kv", seqused_kv),
                      ("block_table", block_table)))
    block_shape = _check_block_shape(block_shape)
    layout_q = _check_layout(layout_q, "layout_q")
    layout_kv = _check_layout(layout_kv, "layout_kv")
    mask_mode_i = int(mask_mode)
    quant_mode_i = int(quant_mode)
    residual_mode_i = int(residual_block_mode)
    _check_quant_requirements(q, k, v, quant_mode_i, optional[2], optional[3], optional[4])
    out_dtype_name = _resolve_out_dtype_name(attention_out_dtype, quant_mode_i)
    call_args = (q, k, v, sparse_block_idx, sparse_block_count, block_shape, *optional, layout_q, layout_kv,
                 int(layout_sparse_pattern), float(softmax_scale), mask_mode_i, quant_mode_i, float(dst_type_max),
                 int(softmax_precision), int(win_left), int(win_right), bool(return_softmax_lse), residual_mode_i,
                 bool(is_consistent_topk), out_dtype_name)
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors + optional):
        return _GenericBlockSparseAttention.apply(*call_args)
    return _extension().generic_block_sparse_attention(*call_args)


# Upstream attaches the mode enumerations to the op callables; keep the same surface.
generic_block_sparse_attention.MaskMode = MaskMode
generic_block_sparse_attention.QuantMode = QuantMode
generic_block_sparse_attention.ResidualBlockMode = ResidualBlockMode


def generic_block_sparse_attention_metadata(sparse_block_idx, sparse_block_count, num_heads_q, num_heads_kv, head_dim,
                                            block_shape, *, cu_seqlens_q=None, cu_seqlens_kv=None, seqused_q=None,
                                            seqused_kv=None, max_seqlen_q=-1, max_seqlen_kv=-1, layout_q="TND",
                                            layout_kv="PA_BBND", layout_sparse_pattern=4, mask_mode=1, quant_mode=0,
                                            softmax_precision=1, win_left=-1, win_right=-1, residual_block_mode=0,
                                            is_consistent_topk=False):
    r"""Pre-compute the generic block-sparse attention scheduler metadata on Ascend.

    The returned int32 tensor encodes the native (core, batch, head, block) work ranges the
    forward kernel consumes. Passing it through ``generic_block_sparse_attention``'s
    ``metadata`` argument saves the per-call internal schedule; when ``None`` is passed the
    forward kernel schedules internally instead, at some host-side scheduling cost.

    Args:
        sparse_block_idx (Tensor): int32 selected KV-block indices, shaped
            ``[num_kv_heads, total_q_blocks, max_kv_block_count]`` (``layout_sparse_pattern=4``).
        sparse_block_count (Tensor): int32 selected-block counts, shaped
            ``[num_kv_heads, total_q_blocks]``.
        num_heads_q (int): number of query heads.
        num_heads_kv (int): number of key/value heads.
        head_dim (int): attention head dimension ``D``.
        block_shape (sequence[int]): sparse block size ``[block_x, block_y]``.

    Keyword Args:
        cu_seqlens_q (Tensor, optional): int32 ``[B+1]`` packed query offsets. Default: ``None``.
        cu_seqlens_kv (Tensor, optional): int32 ``[B+1]`` packed key offsets. Default: ``None``.
        seqused_q (Tensor, optional): int32 ``[B]`` real query lengths. Default: ``None``.
        seqused_kv (Tensor, optional): int32 ``[B]`` real key lengths. Default: ``None``.
        max_seqlen_q (int, optional): largest query length, ``-1`` when unknown. Default: ``-1``.
        max_seqlen_kv (int, optional): largest key length, ``-1`` when unknown. Default: ``-1``.
        layout_q (str, optional): forward query layout. Default: ``"TND"``.
        layout_kv (str, optional): forward key/value layout. Default: ``"PA_BBND"``.
        layout_sparse_pattern (int, optional): sparse tensor layout selector; the native
            operator currently only accepts ``4``. Default: ``4``.
        mask_mode (Union[int, MaskMode], optional): forward mask mode. Default: ``1``.
        quant_mode (Union[int, QuantMode], optional): forward quantization mode. Default: ``0``.
        softmax_precision (int, optional): forward softmax precision. Default: ``1``.
        win_left (int, optional): forward window left size. Default: ``-1``.
        win_right (int, optional): forward window right size. Default: ``-1``.
        residual_block_mode (Union[int, ResidualBlockMode], optional): forward trailing-block
            mode. Default: ``0``.
        is_consistent_topk (bool, optional): forward top-k consistency flag. Default: ``False``.

    Returns:
        Tensor, int32 ``[1024]`` metadata schedule (the upstream bridge's fixed capacity).

    Raises:
        TypeError: If a non-tensor is passed where a Tensor (or ``None``) is required.
        ValueError: If ``block_shape`` is malformed.
        RuntimeError: If the shared bridge or the installed CANN operator is unavailable.

    Note:
        This planner runs on-device and has no autograd rule. All forward keyword arguments
        must be repeated verbatim so the schedule matches the attention call. The metadata
        capacity follows the upstream Python bridge's fixed 1024-slot allocation.

    Supported Platforms:
        ``Ascend``
    """
    _defined_tensor(sparse_block_idx, "sparse_block_idx")
    _defined_tensor(sparse_block_count, "sparse_block_count")
    optional = tuple(_defined_tensor(value, name) for name, value in
                     (("cu_seqlens_q", cu_seqlens_q), ("cu_seqlens_kv", cu_seqlens_kv),
                      ("seqused_q", seqused_q), ("seqused_kv", seqused_kv)))
    block_shape = _check_block_shape(block_shape)
    _check_layout(layout_q, "layout_q")
    _check_layout(layout_kv, "layout_kv")
    return _extension().generic_block_sparse_attention_metadata(
        sparse_block_idx, sparse_block_count, *optional, -1 if max_seqlen_q is None else int(max_seqlen_q),
        -1 if max_seqlen_kv is None else int(max_seqlen_kv), int(num_heads_q), int(num_heads_kv), int(head_dim),
        block_shape, _check_layout(layout_q, "layout_q"), _check_layout(layout_kv, "layout_kv"),
        4 if layout_sparse_pattern is None else int(layout_sparse_pattern),
        int(MaskMode.CAUSAL) if mask_mode is None else int(mask_mode),
        int(QuantMode.NO_QUANT) if quant_mode is None else int(quant_mode),
        1 if softmax_precision is None else int(softmax_precision),
        -1 if win_left is None else int(win_left), -1 if win_right is None else int(win_right),
        int(ResidualBlockMode.MARKED_BY_SPARSE_BLK_IDX) if residual_block_mode is None else int(residual_block_mode),
        bool(is_consistent_topk))


generic_block_sparse_attention_metadata.MaskMode = MaskMode
generic_block_sparse_attention_metadata.QuantMode = QuantMode
generic_block_sparse_attention_metadata.ResidualBlockMode = ResidualBlockMode

__all__ = ["generic_block_sparse_attention", "generic_block_sparse_attention_metadata", "MaskMode", "QuantMode",
           "ResidualBlockMode"]
