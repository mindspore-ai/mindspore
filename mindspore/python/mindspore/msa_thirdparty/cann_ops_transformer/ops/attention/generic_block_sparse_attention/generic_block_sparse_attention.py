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


# The native GenericBlockSparseAttentionGrad consumes the pattern-0 (QSA) form of the sparse
# plan: batched four-dimensional indices, no scheduler metadata or attention mask, equal dense
# Q/KV layouts, FP32 softmax scores, residual_block_mode=1 and a populated FP32 LSE. The
# forward kernel's own accepted configuration (pattern 4 indices, paged KV, precision 1) can
# not be replayed as-is, so the autograd rule gates on the grad contract and diagnoses every
# unmet requirement instead of silently calling with incompatible tensors.
_GRAD_DENSE_LAYOUTS = ("TND", "BSND", "BNSD")


def _backward_contract_problems(metadata, attn_mask, layout_q, layout_kv, layout_sparse_pattern,
                                mask_mode, softmax_precision, residual_block_mode, lse):
    """List every way the saved forward configuration misses the native grad contract."""
    problems = []
    if int(layout_sparse_pattern) != 0:
        problems.append(
            f"layout_sparse_pattern={layout_sparse_pattern}: forward sparse indices cannot be replayed as the "
            "grad contract's pattern 0 (or 1) batched indices; no pattern conversion is implemented, and "
            "pattern 1 additionally needs the GradMetadata scheduler, which this bridge does not expose")
    if metadata is not None:
        problems.append("metadata must be None: the pattern-0 grad contract takes no scheduler metadata")
    if attn_mask is not None:
        problems.append("attn_mask must be None: the pattern-0 grad contract takes no attention mask")
    if int(residual_block_mode) != 1:
        problems.append(f"residual_block_mode={residual_block_mode}: the pattern-0 grad contract requires 1")
    if int(mask_mode) not in (0, 1):
        problems.append(f"mask_mode={mask_mode}: the grad contract supports 0 (non-causal) or 1 (causal) only")
    if layout_q != layout_kv or layout_q not in _GRAD_DENSE_LAYOUTS:
        problems.append(f"layout_q={layout_q!r}/layout_kv={layout_kv!r}: the grad contract requires the same "
                        "dense layout (TND, BSND or BNSD) on both sides")
    if int(softmax_precision) != 0:
        problems.append(f"softmax_precision={softmax_precision}: the grad contract requires 0 (FP32 softmax)")
    if lse is None or lse.numel() == 0:
        problems.append("softmax_lse is empty: the grad contract rejects the empty placeholder; call the "
                        "forward with return_softmax_lse=True and feed the real FP32 LSE")
    elif lse.dtype != torch.float32:
        problems.append(f"softmax_lse dtype is {lse.dtype}: the grad contract requires FLOAT32")
    return problems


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
        # Unconsumed outputs then reach backward as None instead of engine-filled zero
        # tensors, so an unused non-empty softmax_lse no longer trips the LSE rejection.
        ctx.set_materialize_grads(False)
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
        # Only a consumer of the softmax_lse output delivers a non-None grad_lse; consuming
        # the attention output alone leaves it None (materialize_grads is disabled).
        if grad_lse is not None:
            raise RuntimeError("generic_block_sparse_attention: gradients through softmax_lse are not supported")
        if grad_attn is None:
            return (None,) * 31
        q, k, v, sparse_block_idx, sparse_block_count, attn, lse = ctx.saved_tensors
        (block_shape, metadata, attn_mask, cu_seqlens_q, cu_seqlens_kv, seqused_q, seqused_kv, layout_q, layout_kv,
         layout_sparse_pattern, softmax_scale, mask_mode, softmax_precision, win_left, win_right,
         residual_block_mode, is_consistent_topk) = ctx._gbsa_backward
        problems = _backward_contract_problems(metadata, attn_mask, layout_q, layout_kv, layout_sparse_pattern,
                                               mask_mode, softmax_precision, residual_block_mode, lse)
        if problems:
            raise RuntimeError(
                "generic_block_sparse_attention: the saved forward configuration does not satisfy the native "
                "grad contract (pattern 0, same dense layouts, precision 0, residual_block_mode 1, populated "
                "FP32 softmax_lse), so no gradient is available:\n  - " + "\n  - ".join(problems))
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
            ``generic_block_sparse_attention_metadata``. The forward contract requires the
            generated metadata tensor, and it must be re-planned for every distinct
            attention call. Default: ``None``.
        attn_mask (Tensor, optional): extra mask; ``mask_mode=3`` (union) requires an
            int32/bool exact mask. Default: ``None``.
        q_dequant_scale (Tensor, optional): Q dequant scale, required by
            ``quant_mode=4``. Default: ``None``.
        k_dequant_scale (Tensor, optional): K dequant scale, required by
            ``quant_mode=4`` and ``quant_mode=8``. Default: ``None``.
        v_dequant_scale (Tensor, optional): V dequant scale, required by
            ``quant_mode=4`` and ``quant_mode=8``. Default: ``None``.
        p_quant_scale (Tensor, optional): P quant scale. Default: ``None``.
        cu_seqlens_q (Tensor, optional): int64 ``[B+1]`` packed query offsets; required
            by ``TND``. Default: ``None``.
        cu_seqlens_kv (Tensor, optional): int64 ``[B+1]`` packed key offsets; required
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
            (layout combination, ``D`` range, quantization matrix, and so on); the
            autograd backward also raises a diagnostic RuntimeError listing every
            unmet native grad-contract requirement.

    Note:
        Ascend PyNative execution only; no graph mode. The output carries a first-order
        autograd rule, but the native grad contract (pattern 0 batched indices, no
        scheduler metadata or attention mask, same dense layouts, precision 0,
        residual_block_mode 1, populated FP32 softmax_lse) cannot be produced by the
        configuration this forward kernel accepts, so the autograd backward diagnoses an
        unsupported configuration instead of replaying incompatible forward tensors and
        training through the auto-differentiated entry is not available. A backward pass
        is run by calling ``generic_block_sparse_attention_grad`` directly with
        grad-contract inputs (see its documentation). Gradients through the returned
        ``softmax_lse`` are not supported in either path.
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
        >>> from cann_ops_transformer import generic_block_sparse_attention, \
        ...     generic_block_sparse_attention_metadata
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> q_len, kv_len, n, d, page = 8, 64, 2, 128, 128
        >>> cu_q = torch.tensor(np.array([0, q_len], dtype=np.int64))
        >>> seq_kv = torch.tensor(np.array([kv_len], dtype=np.int32))
        >>> q = torch.randn((q_len, n, d), dtype=torch.float16)
        >>> pages = (kv_len + page - 1) // page
        >>> k_page = torch.randn((pages, page, n, d), dtype=torch.float16)
        >>> v_page = torch.randn((pages, page, n, d), dtype=torch.float16)
        >>> table = torch.tensor(np.arange(pages, dtype=np.int32).reshape(1, pages))
        >>> idx = torch.zeros((1, q_len, pages), dtype=torch.int32)
        >>> cnt = torch.full((1, q_len), pages, dtype=torch.int32)
        >>> metadata = generic_block_sparse_attention_metadata(
        ...     idx, cnt, n, 1, d, [1, page], cu_seqlens_q=cu_q, seqused_kv=seq_kv,
        ...     max_seqlen_q=q_len, max_seqlen_kv=kv_len, layout_kv="PA_BBND", mask_mode=1)
        >>> attn, lse = generic_block_sparse_attention(q, k_page, v_page, idx, cnt, [1, page],
        ...     metadata=metadata, cu_seqlens_q=cu_q, seqused_kv=seq_kv, block_table=table,
        ...     layout_kv="PA_BBND", softmax_scale=d ** -0.5, mask_mode=1)
        >>> print(tuple(attn.shape))
        (8, 2, 128)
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
    forward kernel consumes. Pass it through ``generic_block_sparse_attention``'s
    ``metadata`` argument: the forward contract requires the generated metadata, and the
    schedule depends on every listed argument, so re-plan it whenever any argument of the
    attention call changes instead of reusing an unrelated schedule.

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
        cu_seqlens_q (Tensor, optional): int64 ``[B+1]`` packed query offsets. Default: ``None``.
        cu_seqlens_kv (Tensor, optional): int64 ``[B+1]`` packed key offsets. Default: ``None``.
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
    # Normalize the upstream-nullable keyword values to their documented defaults first and
    # validate once, so an explicit ``None`` behaves exactly like an omitted argument (the
    # upstream bridge accepts both; the layouts are nullable strings in its schema).
    layout_q = "TND" if layout_q is None else _check_layout(layout_q, "layout_q")
    layout_kv = "PA_BBND" if layout_kv is None else _check_layout(layout_kv, "layout_kv")
    return _extension().generic_block_sparse_attention_metadata(
        sparse_block_idx, sparse_block_count, *optional, -1 if max_seqlen_q is None else int(max_seqlen_q),
        -1 if max_seqlen_kv is None else int(max_seqlen_kv), int(num_heads_q), int(num_heads_kv), int(head_dim),
        block_shape, layout_q, layout_kv,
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
