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
"""MindSpore bridge for the native CANN SparseFlashMla operator family (forward + planner)."""

from enum import IntEnum

from mindspore import msadapter as torch


class OriMaskMode(IntEnum):
    """``ori_mask_mode`` values, frozen to the aclnn ``oriMaskMode`` enumeration."""

    NO_MASK = 0
    RIGHT_DOWN_CAUSAL = 3
    BAND = 4


class CmpMaskMode(IntEnum):
    """``cmp_mask_mode`` values, frozen to the aclnn ``cmpMaskMode`` enumeration."""

    NO_MASK = 0
    RIGHT_DOWN_CAUSAL = 3


class TopkValueMode(IntEnum):
    """``topk_value_mode`` values, frozen to the aclnn ``topkValueMode`` enumeration."""

    # 稀疏索引表示逻辑 token 索引
    LOGICAL_TOKEN = 1
    # PA_BBND 布局下稀疏索引表示物理 token offset（physical_block_id * block_size + offset_in_block）
    PHYSICAL_TOKEN_OFFSET = 2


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


def _check_layout(value, name):
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _check_positive_int(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, but got {value!r}")
    return int(value)


# Reverse mode uses forward(ctx, ...) and backward. Overriding setup_context would change the calling convention.
def _cu_max_seqlen(cu_seqlens):
    """Largest per-batch sequence length from a cumulative-length tensor; 0 when absent."""
    if cu_seqlens is None:
        return 0
    values = [int(v) for v in cu_seqlens.asnumpy()]
    if len(values) < 2:
        return 0
    return max(values[i + 1] - values[i] for i in range(len(values) - 1))


def _backward_scalars(q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices, cu_seqlens_q,
                      cu_seqlens_ori_kv, cu_seqlens_cmp_kv, layout_q, layout_kv):
    """Derive the scalar block the grad_metadata planner needs from the forward tensors.

    The gradient kernel consumes a schedule produced by the GRAD_METADATA planner -- pairing it
    with the forward schedule yields silently all-zero gradients (verified on-device) -- and that
    planner takes the forward scenario as explicit scalars, which the forward operator itself
    derives from the tensor shapes.
    """
    num_heads_q = int(q.shape[-2])
    head_dim = int(q.shape[-1])
    kv_ref = ori_kv if ori_kv is not None else cmp_kv
    num_heads_kv = int(kv_ref.shape[-2]) if kv_ref is not None else 1
    if layout_q == "TND":
        batch_size = int(cu_seqlens_q.shape[0]) - 1 if cu_seqlens_q is not None else 1
        max_seqlen_q = _cu_max_seqlen(cu_seqlens_q)
    else:
        batch_size = int(q.shape[0])
        max_seqlen_q = int(q.shape[1])
    if layout_kv == "TND":
        max_seqlen_ori_kv = _cu_max_seqlen(cu_seqlens_ori_kv)
        max_seqlen_cmp_kv = _cu_max_seqlen(cu_seqlens_cmp_kv)
    elif layout_kv == "PA_BBND":
        max_seqlen_ori_kv = int(ori_kv.shape[0]) * int(ori_kv.shape[1]) if ori_kv is not None else 0
        max_seqlen_cmp_kv = int(cmp_kv.shape[0]) * int(cmp_kv.shape[1]) if cmp_kv is not None else 0
    else:
        max_seqlen_ori_kv = int(ori_kv.shape[1]) if ori_kv is not None else 0
        max_seqlen_cmp_kv = int(cmp_kv.shape[1]) if cmp_kv is not None else 0
    return (num_heads_q, num_heads_kv, head_dim, batch_size, max_seqlen_q, max_seqlen_ori_kv,
            max_seqlen_cmp_kv,
            int(ori_sparse_indices.shape[-1]) if ori_sparse_indices is not None else 0,
            int(cmp_sparse_indices.shape[-1]) if cmp_sparse_indices is not None else 0)


class _SparseFlashMla(torch.autograd.Function):  # pylint: disable=abstract-method
    """Connect the sparse MLA forward to its first-order gradient operator."""

    @staticmethod
    def forward(ctx, q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices, ori_block_table, cmp_block_table,
                cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
                cmp_residual_kv, ori_topk_length, cmp_topk_length, sinks, metadata, layout_q, layout_kv,
                softmax_scale, cmp_ratio, ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right, topk_value_mode,
                return_softmax_lse):
        """Run the forward kernel and save everything the gradient operator consumes."""
        # The gradient kernel consumes the forward LSE (P = exp(qk - lse)): feeding it the empty
        # placeholder produces silently wrong gradients (verified on-device), so the autograd path
        # always materializes the real LSE and saves it, whatever the caller asked for.
        attn, lse = _extension().sparse_flash_mla(
            q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices, ori_block_table, cmp_block_table,
            cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
            cmp_residual_kv, ori_topk_length, cmp_topk_length, sinks, metadata, layout_q, layout_kv, softmax_scale,
            cmp_ratio, ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right, topk_value_mode, True)
        ctx.save_for_backward(q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices, sinks, attn, lse)
        # The framework's default gradient materialization hands back a zero-filled tensor (not
        # None) for an unused output, which is indistinguishable from a real LSE gradient here.
        # Disabling materialization makes the engine pass None for every unused output, so the
        # backward can tell "attention-only backward" from "gradients through softmax_lse".
        ctx.set_materialize_grads(False)
        ctx._smla_backward = (cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv,
                              seqused_cmp_kv, cmp_residual_kv, ori_topk_length, cmp_topk_length,
                              layout_q, layout_kv, softmax_scale, cmp_ratio, ori_mask_mode, cmp_mask_mode,
                              ori_win_left, ori_win_right,
                              _backward_scalars(q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
                                                cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv,
                                                layout_q, layout_kv))
        if return_softmax_lse:
            return attn, lse
        return attn, torch.zeros((0,), dtype=torch.float32)

    @staticmethod
    def backward(ctx, grad_attn, grad_lse):
        """Return a gradient for each forward argument, in the public argument order."""
        # With materialize_grads disabled the engine passes None for every unused output; a
        # non-None grad_lse therefore means the caller actually differentiated through the LSE.
        if grad_lse is not None:
            raise RuntimeError("sparse_flash_mla: gradients through softmax_lse are not supported")
        q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices, sinks, attn, lse = ctx.saved_tensors
        (cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
         cmp_residual_kv, ori_topk_length, cmp_topk_length, layout_q, layout_kv, softmax_scale, cmp_ratio,
         ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right, scalars) = ctx._smla_backward
        # The gradient kernel consumes a schedule from the grad_metadata planner; the forward
        # schedule makes it produce all-zero gradients, so the planner is re-run here with the
        # saved forward scenario (num_heads_q, num_heads_kv, head_dim, batch_size, max_seqlen_q,
        # max_seqlen_ori_kv, max_seqlen_cmp_kv, ori_topk, cmp_topk).
        metadata = _extension().sparse_flash_mla_grad_metadata(
            cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv,
            cmp_residual_kv, ori_topk_length, cmp_topk_length, scalars[0], scalars[1], scalars[2], scalars[3],
            scalars[4], scalars[5], scalars[6], scalars[7], scalars[8], int(cmp_ratio), int(ori_mask_mode),
            int(cmp_mask_mode), int(ori_win_left), int(ori_win_right), layout_q, layout_kv,
            ori_kv is not None, cmp_kv is not None)
        outputs = _extension().sparse_flash_mla_grad(
            q, grad_attn, attn, lse, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices, cu_seqlens_q,
            cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv, cmp_residual_kv,
            ori_topk_length, cmp_topk_length, sinks, metadata, layout_q, layout_kv, softmax_scale, cmp_ratio,
            ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right)
        dq, dori_kv, dcmp_kv, dsinks = outputs[0], outputs[1], outputs[2], outputs[3]
        # Absent forward optionals have empty shape-[0] gradient slots; they carry no gradient.
        if ori_kv is None:
            dori_kv = None
        if cmp_kv is None:
            dcmp_kv = None
        if sinks is None:
            dsinks = None
        # Gradient slots follow the forward argument order: q, ori_kv, cmp_kv are positions 0-2,
        # ori_sparse_indices..cmp_topk_length (13 tensor optionals) take 3-15, sinks is 16, and the
        # remaining metadata/attribute arguments take 17-27.
        return (dq, dori_kv, dcmp_kv) + (None,) * 13 + (dsinks,) + (None,) * 11


def sparse_flash_mla(q, *, ori_kv=None, cmp_kv=None, ori_sparse_indices=None, cmp_sparse_indices=None,
                     ori_block_table=None, cmp_block_table=None, cu_seqlens_q=None, cu_seqlens_ori_kv=None,
                     cu_seqlens_cmp_kv=None, seqused_q=None, seqused_ori_kv=None, seqused_cmp_kv=None,
                     cmp_residual_kv=None, ori_topk_length=None, cmp_topk_length=None, sinks=None, metadata=None,
                     softmax_scale=1.0, cmp_ratio=1, ori_mask_mode=0, cmp_mask_mode=0, ori_win_left=-1,
                     ori_win_right=-1, layout_q="BSND", layout_kv="BSND", topk_value_mode=1,
                     return_softmax_lse=False):
    r"""Compute the shared-KV sparse MLA attention on Ascend.

    The operator implements sparse attention over a Key-Value-shared cache supporting SWA
    (sliding window), CSA (TopK-sparse compressed KV) and HCA (dense compressed KV) scenarios,
    with an Online-Softmax (Flash Attention V2) accumulation and optional ``sinks`` attention
    sinks. ``metadata`` comes from :func:`sparse_flash_mla_metadata`; the upstream contract
    expects the planner call before every attention call.

    Args:
        q (Tensor): Query, float16 or bfloat16. ``BSND`` ``[B, S1, N1, D]`` or ``TND``
            ``[T1, N1, D]`` layout; ``D`` is 512 (nope 448 + RoPE 64) on Ascend 950/960.

    Keyword Args:
        ori_kv (Tensor, optional): original shared KV cache, same dtype as ``q``. ``BSND``/``TND``
            dense storage or ``PA_BBND`` paged cache; ``N2`` is 1 on Ascend 950/960. Default: ``None``.
        cmp_kv (Tensor, optional): compressed shared KV cache (CSA/HCA scenarios). Default: ``None``.
        ori_sparse_indices (Tensor, optional): int32 TopK indices into ``ori_kv`` for the sparse SWA
            scenario; ``-1`` marks invalid entries. Default: ``None``.
        cmp_sparse_indices (Tensor, optional): int32 TopK indices into ``cmp_kv`` for CSA.
            Default: ``None``.
        ori_block_table (Tensor, optional): int32 paged-KV block table for ``ori_kv``
            (``PA_BBND``). Default: ``None``.
        cmp_block_table (Tensor, optional): int32 paged-KV block table for ``cmp_kv``
            (``PA_BBND``). Default: ``None``.
        cu_seqlens_q (Tensor, optional): int32 ``[B+1]`` cumulative query lengths (``TND``).
            Default: ``None``.
        cu_seqlens_ori_kv (Tensor, optional): int32 ``[B+1]`` cumulative ``ori_kv`` lengths
            (``TND`` KV). Default: ``None``.
        cu_seqlens_cmp_kv (Tensor, optional): int32 ``[B+1]`` cumulative ``cmp_kv`` lengths.
            Default: ``None``.
        seqused_q (Tensor, optional): int32 ``[B]`` real query lengths per batch. Default: ``None``.
        seqused_ori_kv (Tensor, optional): int32 ``[B]`` real ``ori_kv`` lengths per batch.
            Default: ``None``.
        seqused_cmp_kv (Tensor, optional): int32 ``[B]`` logical compressed-KV lengths per batch.
            Default: ``None``.
        cmp_residual_kv (Tensor, optional): int32 ``[B]`` compression residues restoring the
            pre-compression KV length (``cmp_mask_mode=3`` with ``cmp_ratio != 1``).
            Default: ``None``.
        ori_topk_length (Tensor, optional): int32 per-token counts of valid sparse entries for
            ``ori_sparse_indices`` (sparse SWA). Default: ``None``.
        cmp_topk_length (Tensor, optional): int32 per-token TopK counts for CSA with
            ``cmp_mask_mode=0``. Default: ``None``.
        sinks (Tensor, optional): float32 ``[N1]`` attention sinks used as the initial per-row
            softmax maximum. Default: ``None``.
        metadata (Tensor, optional): int32 planner schedule from
            :func:`sparse_flash_mla_metadata`. Default: ``None``.
        softmax_scale (float, optional): attention scale; typically :math:`1/\sqrt{D}`.
            Default: ``1.0``.
        cmp_ratio (int, optional): compression ratio of ``cmp_kv``, 1-128. Default: ``1``.
        ori_mask_mode (Union[int, OriMaskMode], optional): ``0`` no mask, ``3``
            right-down causal, ``4`` band. Default: ``OriMaskMode.NO_MASK``.
        cmp_mask_mode (Union[int, CmpMaskMode], optional): ``0`` no mask, ``3`` right-down
            causal. Default: ``CmpMaskMode.NO_MASK``.
        ori_win_left (int, optional): extra tokens visible to the left of the causal boundary
            (``ori_mask_mode=4``); ``-1`` means unbounded. Default: ``-1``.
        ori_win_right (int, optional): extra tokens visible to the right of the causal boundary
            (``ori_mask_mode=4``); ``-1`` means unbounded. Default: ``-1``.
        layout_q (str, optional): ``"BSND"`` or ``"TND"``. Default: ``"BSND"``.
        layout_kv (str, optional): ``"BSND"``, ``"TND"`` or ``"PA_BBND"``. Default: ``"BSND"``.
        topk_value_mode (Union[int, TopkValueMode], optional): ``1`` logical token indices, ``2``
            physical token offsets (``PA_BBND``). Default: ``TopkValueMode.LOGICAL_TOKEN``.
        return_softmax_lse (bool, optional): also return the float32 log-sum-exp tensor; without
            it an empty placeholder tensor is returned instead. The autograd path materializes
            the real LSE internally regardless (the gradient kernel consumes it).
            Default: ``False``.

    Returns:
        tuple[Tensor, Tensor], the attention output (same shape and dtype as ``q``) and the
        float32 log-sum-exp. When ``return_softmax_lse`` is ``False`` the LSE tensor is empty;
        otherwise it is ``[B, N2, S1, N1/N2]`` for ``BSND`` or ``[N2, T1, N1/N2]`` for ``TND``.

    Raises:
        TypeError: If a non-tensor is passed where a Tensor (or ``None``) is required, or a layout
            argument is not a str.
        RuntimeError: If the shared bridge or the installed CANN operator is unavailable, or the
            native operator rejects chip-specific constraints (layout combination, ``D``,
            head counts, scenario matrix, missing planner metadata, and so on).

    Note:
        Ascend PyNative supports first-order gradients: the output carries an autograd rule backed
        by ``sparse_flash_mla_grad``. The gradient kernel consumes a schedule from
        :func:`sparse_flash_mla_grad_metadata` (not the forward schedule), so the autograd rule
        re-runs that planner automatically with the saved forward scenario; an explicitly passed
        ``metadata`` argument is only consumed by the attention call itself. The gradient kernel
        also consumes the forward LSE (``P = exp(qk - lse)``), so the autograd rule always
        materializes the real LSE internally even when ``return_softmax_lse=False`` -- the
        user-facing LSE stays the documented empty placeholder, and feeding the empty placeholder
        to the gradient operator directly produces silently wrong gradients (verified on-device).
        Gradients through the returned ``softmax_lse`` are not supported. The ``BSND``/``PA_BBND``
        and ``TND``/``PA_BBND`` layout combinations have no backward (the gradient operators
        accept ``BSND``/``TND`` KV layouts only). Per the upstream product table the operator
        supports Ascend 950PR/950DT, Ascend 960DT, Atlas A3 and Atlas A2 series; ``D=512``/``N2=1``
        and the scenario gates are chip-dependent and owned by the native operator. The operator
        ships with the CANN built-in ops-transformer component; the shared MSAdapter bridge is
        prebuilt with MindSpore and loaded on first use.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> from cann_ops_transformer import sparse_flash_mla, sparse_flash_mla_metadata
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> b, s1, s2, n1, d = 1, 32, 64, 2, 512
        >>> q = torch.randn((b, s1, n1, d), dtype=torch.float16)
        >>> kv = torch.randn((b, s2, 1, d), dtype=torch.float16)
        >>> sinks = torch.randn((n1,), dtype=torch.float32)
        >>> metadata = sparse_flash_mla_metadata(n1, 1, d, batch_size=b, max_seqlen_q=s1,
        ...     max_seqlen_ori_kv=s2, layout_q="BSND", layout_kv="BSND")
        >>> attn, lse = sparse_flash_mla(q, ori_kv=kv, sinks=sinks, metadata=metadata,
        ...     ori_mask_mode=3, layout_q="BSND", layout_kv="BSND")
        >>> print(tuple(attn.shape))
        (1, 32, 2, 512)
    """
    tensors = (_defined_tensor(q, "q"),)
    optional = tuple(_defined_tensor(value, name) for name, value in
                     (("ori_kv", ori_kv), ("cmp_kv", cmp_kv), ("ori_sparse_indices", ori_sparse_indices),
                      ("cmp_sparse_indices", cmp_sparse_indices), ("ori_block_table", ori_block_table),
                      ("cmp_block_table", cmp_block_table), ("cu_seqlens_q", cu_seqlens_q),
                      ("cu_seqlens_ori_kv", cu_seqlens_ori_kv), ("cu_seqlens_cmp_kv", cu_seqlens_cmp_kv),
                      ("seqused_q", seqused_q), ("seqused_ori_kv", seqused_ori_kv),
                      ("seqused_cmp_kv", seqused_cmp_kv), ("cmp_residual_kv", cmp_residual_kv),
                      ("ori_topk_length", ori_topk_length), ("cmp_topk_length", cmp_topk_length),
                      ("sinks", sinks), ("metadata", metadata)))
    _check_layout(layout_q, "layout_q")
    _check_layout(layout_kv, "layout_kv")
    call_args = (*tensors, *optional, layout_q, layout_kv, float(softmax_scale), int(cmp_ratio),
                 int(ori_mask_mode), int(cmp_mask_mode), int(ori_win_left), int(ori_win_right),
                 int(topk_value_mode), bool(return_softmax_lse))
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors + optional):
        return _SparseFlashMla.apply(*call_args)
    return _extension().sparse_flash_mla(*call_args)


sparse_flash_mla.OriMaskMode = OriMaskMode
sparse_flash_mla.CmpMaskMode = CmpMaskMode
sparse_flash_mla.TopkValueMode = TopkValueMode


def sparse_flash_mla_metadata(num_heads_q, num_heads_kv, head_dim, *, cu_seqlens_q=None, cu_seqlens_ori_kv=None,
                              cu_seqlens_cmp_kv=None, seqused_q=None, seqused_ori_kv=None, seqused_cmp_kv=None,
                              cmp_residual_kv=None, ori_topk_length=None, cmp_topk_length=None, batch_size=None,
                              max_seqlen_q=None, max_seqlen_ori_kv=None, max_seqlen_cmp_kv=None, ori_topk=None,
                              cmp_topk=None, cmp_ratio=None, ori_mask_mode=None, cmp_mask_mode=None,
                              ori_win_left=None, ori_win_right=None, layout_q=None, layout_kv=None,
                              has_ori_kv=None, has_cmp_kv=None):
    r"""Pre-compute the sparse MLA scheduler metadata on Ascend.

    The returned int32 tensor encodes the native per-core task list the forward kernel consumes.
    Passing it through :func:`sparse_flash_mla`'s ``metadata`` argument is the documented pairing:
    the planner must run with the same scenario attributes as the attention call that consumes it.

    Args:
        num_heads_q (int): number of query heads ``N1`` (1-128).
        num_heads_kv (int): number of KV heads ``N2`` (1 on Ascend 950/960).
        head_dim (int): attention head dimension ``D`` (512 on Ascend 950/960).

    Keyword Args:
        cu_seqlens_q (Tensor, optional): int32 ``[B+1]`` cumulative query lengths (``TND``).
            Default: ``None``.
        cu_seqlens_ori_kv (Tensor, optional): int32 ``[B+1]`` cumulative ``ori_kv`` lengths.
            Default: ``None``.
        cu_seqlens_cmp_kv (Tensor, optional): int32 ``[B+1]`` cumulative ``cmp_kv`` lengths.
            Default: ``None``.
        seqused_q (Tensor, optional): int32 ``[B]`` real query lengths. Default: ``None``.
        seqused_ori_kv (Tensor, optional): int32 ``[B]`` real ``ori_kv`` lengths. Default: ``None``.
        seqused_cmp_kv (Tensor, optional): int32 ``[B]`` logical compressed-KV lengths.
            Default: ``None``.
        cmp_residual_kv (Tensor, optional): int32 ``[B]`` compression residues. Default: ``None``.
        ori_topk_length (Tensor, optional): int32 valid sparse entry counts. Default: ``None``.
        cmp_topk_length (Tensor, optional): int32 TopK counts for CSA. Default: ``None``.
        batch_size (int, optional): batch size, ``0`` when unknown. Default: ``None``.
        max_seqlen_q (int, optional): largest query length, ``0`` when unknown. Default: ``None``.
        max_seqlen_ori_kv (int, optional): largest original KV length, ``0`` when unknown.
            Default: ``None``.
        max_seqlen_cmp_kv (int, optional): largest compressed KV length, ``0`` when unknown.
            Default: ``None``.
        ori_topk (int, optional): sparse SWA TopK count (last dim of ``ori_sparse_indices``),
            ``0`` when unused. Default: ``None``.
        cmp_topk (int, optional): CSA TopK count (last dim of ``cmp_sparse_indices``), ``0`` when
            unused. Default: ``None``.
        cmp_ratio (int, optional): compression ratio, ``1`` when unused. Default: ``None``.
        ori_mask_mode (int, optional): forward ``ori_mask_mode``, ``0`` when unused.
            Default: ``None``.
        cmp_mask_mode (int, optional): forward ``cmp_mask_mode``, ``0`` when unused.
            Default: ``None``.
        ori_win_left (int, optional): forward window left size, ``-1`` when unused.
            Default: ``None``.
        ori_win_right (int, optional): forward window right size, ``-1`` when unused.
            Default: ``None``.
        layout_q (str, optional): forward query layout, ``"BSND"`` when unused. Default: ``None``.
        layout_kv (str, optional): forward KV layout, ``"BSND"`` when unused. Default: ``None``.
        has_ori_kv (bool, optional): whether the paired attention call passes ``ori_kv``.
            Default: ``None`` (treated as ``True``).
        has_cmp_kv (bool, optional): whether the paired attention call passes ``cmp_kv``.
            Default: ``None`` (treated as ``True``).

    Returns:
        Tensor, int32 planner schedule. The capacity is the kernel-required metadata size
        (``ceil((9 * AIC + 8 * AIV) / 1024) * 1024`` int32 words per the vendored aclnn contract),
        self-certified against the installed kernel at the first call and cached per process --
        runtimes may expose restricted per-thread core counts, so the kernel's own shape
        validation is the authoritative source.

    Raises:
        TypeError: If a non-tensor is passed where a Tensor (or ``None``) is required, or a layout
            argument is not a str.
        ValueError: If the head arguments are not positive integers.
        RuntimeError: If the shared bridge or the installed CANN operator is unavailable, or no
            metadata capacity is accepted by the installed kernel.

    Note:
        This planner runs on-device and has no autograd rule. All forward scenario attributes must
        be repeated verbatim so the schedule matches the attention call. On SoCs outside the
        Ascend950 family the paired forward consumes the metadata slot differently; the capacity
        discovered at runtime follows the installed SoC automatically.

    Supported Platforms:
        ``Ascend``
    """
    optional = tuple(_defined_tensor(value, name) for name, value in
                     (("cu_seqlens_q", cu_seqlens_q), ("cu_seqlens_ori_kv", cu_seqlens_ori_kv),
                      ("cu_seqlens_cmp_kv", cu_seqlens_cmp_kv), ("seqused_q", seqused_q),
                      ("seqused_ori_kv", seqused_ori_kv), ("seqused_cmp_kv", seqused_cmp_kv),
                      ("cmp_residual_kv", cmp_residual_kv), ("ori_topk_length", ori_topk_length),
                      ("cmp_topk_length", cmp_topk_length)))
    _check_positive_int(num_heads_q, "num_heads_q")
    _check_positive_int(num_heads_kv, "num_heads_kv")
    _check_positive_int(head_dim, "head_dim")
    return _extension().sparse_flash_mla_metadata(
        *optional, int(num_heads_q), int(num_heads_kv), int(head_dim),
        0 if batch_size is None else int(batch_size),
        0 if max_seqlen_q is None else int(max_seqlen_q),
        0 if max_seqlen_ori_kv is None else int(max_seqlen_ori_kv),
        0 if max_seqlen_cmp_kv is None else int(max_seqlen_cmp_kv),
        0 if ori_topk is None else int(ori_topk),
        0 if cmp_topk is None else int(cmp_topk),
        1 if cmp_ratio is None else int(cmp_ratio),
        0 if ori_mask_mode is None else int(ori_mask_mode),
        0 if cmp_mask_mode is None else int(cmp_mask_mode),
        -1 if ori_win_left is None else int(ori_win_left),
        -1 if ori_win_right is None else int(ori_win_right),
        _check_layout("BSND" if layout_q is None else layout_q, "layout_q"),
        _check_layout("BSND" if layout_kv is None else layout_kv, "layout_kv"),
        True if has_ori_kv is None else bool(has_ori_kv),
        True if has_cmp_kv is None else bool(has_cmp_kv))


__all__ = ["sparse_flash_mla", "sparse_flash_mla_metadata", "OriMaskMode", "CmpMaskMode", "TopkValueMode"]
