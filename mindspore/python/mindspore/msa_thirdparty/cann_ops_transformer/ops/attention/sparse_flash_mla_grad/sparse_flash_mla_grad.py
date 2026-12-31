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
"""MindSpore bridge for the native CANN SparseFlashMlaGrad operator family (backward + planner)."""

from mindspore import msadapter as torch

from ..sparse_flash_mla import CmpMaskMode, OriMaskMode, TopkValueMode  # pylint: disable=unused-import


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


def sparse_flash_mla_grad(q, dout, attn_out, softmax_lse, ori_kv=None, cmp_kv=None, ori_sparse_indices=None,
                          cmp_sparse_indices=None, cu_seqlens_q=None, cu_seqlens_ori_kv=None,
                          cu_seqlens_cmp_kv=None, seqused_q=None, seqused_ori_kv=None, seqused_cmp_kv=None,
                          cmp_residual_kv=None, ori_topk_length=None, cmp_topk_length=None, sinks=None,
                          metadata=None, softmax_scale=None, cmp_ratio=None, ori_mask_mode=0, cmp_mask_mode=0,
                          ori_win_left=-1, ori_win_right=-1, layout_q="BSND", layout_kv="BSND"):
    r"""Compute the first-order gradients of the sparse MLA attention on Ascend.

    This is the raw backward stage of :func:`sparse_flash_mla`. The adapter autograd rule of the
    forward operator calls it with the tensors saved at forward time; calling it directly is only
    needed when replaying a backward pass manually.

    Args:
        q (Tensor): Forward query, in the layout passed to the forward operator.
        dout (Tensor): Gradient of the attention output; shape follows ``q``.
        attn_out (Tensor): Forward attention output, required by the native backward for its
            internal reductions.
        softmax_lse (Tensor): Forward log-sum-exp tensor, i.e. the second output of a forward call
            made with ``return_softmax_lse=True``. The empty placeholder returned without it is
            rejected: the kernel consumes ``P = exp(qk - lse)`` and silently miscomputes the ``q``
            gradients from the placeholder (measured on-device).

    Keyword Args:
        ori_kv (Tensor, optional): forward original KV cache. Default: ``None``.
        cmp_kv (Tensor, optional): forward compressed KV cache. Default: ``None``.
        ori_sparse_indices (Tensor, optional): forward sparse SWA TopK indices. Default: ``None``.
        cmp_sparse_indices (Tensor, optional): forward CSA TopK indices. Default: ``None``.
        cu_seqlens_q (Tensor, optional): int32 ``[B+1]`` cumulative query lengths. Default: ``None``.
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
        sinks (Tensor, optional): forward float32 ``[N1]`` attention sinks. Default: ``None``.
        metadata (Tensor, optional): int32 planner schedule from
            :func:`sparse_flash_mla_grad_metadata` (the backward planner; the forward planner's
            schedule makes the gradient all zeros). Default: ``None``.
        softmax_scale (float, optional): forward attention scale; ``None`` resolves to
            :math:`1/\sqrt{D}` with ``D = q.shape[-1]``. Default: ``None``.
        cmp_ratio (int, optional): forward compression ratio; ``None`` resolves to ``1``.
            Default: ``None``.
        ori_mask_mode (int, optional): forward ``ori_mask_mode``. Default: ``0``.
        cmp_mask_mode (int, optional): forward ``cmp_mask_mode``. Default: ``0``.
        ori_win_left (int, optional): forward window left size. Default: ``-1``.
        ori_win_right (int, optional): forward window right size. Default: ``-1``.
        layout_q (str, optional): forward query layout. Default: ``"BSND"``.
        layout_kv (str, optional): forward KV layout. Default: ``"BSND"``.

    Returns:
        tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], gradients of ``q``, ``ori_kv``,
        ``cmp_kv`` and ``sinks`` in that order, followed by the ``ori_sparse_indices``-shaped and
        ``cmp_sparse_indices``-shaped float32 softmax L1-norm diagnostics. Absent forward inputs
        come back as empty (shape ``[0]``) tensors, mirroring the upstream bridge.

    Raises:
        TypeError: If a non-tensor is passed where a Tensor (or ``None``) is required, or a layout
            argument is not a str.
        RuntimeError: If the shared bridge or the installed CANN operator is unavailable, or the
            native operator rejects chip-specific constraints.

    Note:
        Only Ascend PyNative raw backward execution is provided; this gradient stage has no
        autograd rule of its own and higher-order gradients are not covered. All keyword arguments
        must repeat the values used at forward time; the native operator validates the
        configuration itself. The ``metadata`` schedule must come from
        :func:`sparse_flash_mla_grad_metadata` -- pairing this operator with the forward planner's
        schedule produces silently all-zero gradients (verified on-device). ``layout_kv`` accepts
        ``BSND``/``TND`` only: the paged ``PA_BBND`` cache has no backward. Per the upstream
        product table the operator supports Ascend 950PR/950DT, Ascend 960DT, Atlas A3 and Atlas
        A2 series. The operator ships with the CANN built-in ops-transformer component; the shared
        MSAdapter bridge is prebuilt with MindSpore and loaded on first use.

    Supported Platforms:
        ``Ascend``
    """
    required = (_defined_tensor(q, "q"), _defined_tensor(dout, "dout"), _defined_tensor(attn_out, "attn_out"),
                _defined_tensor(softmax_lse, "softmax_lse"))
    optional = tuple(_defined_tensor(value, name) for name, value in
                     (("ori_kv", ori_kv), ("cmp_kv", cmp_kv), ("ori_sparse_indices", ori_sparse_indices),
                      ("cmp_sparse_indices", cmp_sparse_indices), ("cu_seqlens_q", cu_seqlens_q),
                      ("cu_seqlens_ori_kv", cu_seqlens_ori_kv), ("cu_seqlens_cmp_kv", cu_seqlens_cmp_kv),
                      ("seqused_q", seqused_q), ("seqused_ori_kv", seqused_ori_kv),
                      ("seqused_cmp_kv", seqused_cmp_kv), ("cmp_residual_kv", cmp_residual_kv),
                      ("ori_topk_length", ori_topk_length), ("cmp_topk_length", cmp_topk_length),
                      ("sinks", sinks), ("metadata", metadata)))
    _check_layout(layout_q, "layout_q")
    _check_layout(layout_kv, "layout_kv")
    # The empty placeholder the forward returns without return_softmax_lse is not a legal grad
    # input: the kernel consumes P = exp(qk - lse) and produced silently wrong q gradients
    # (~38 relative error) from it on-device. Reject it up front and validate the documented LSE
    # shape family ([B, N2, S1, N1/N2] for BSND, [N2, T1, N1/N2] for TND). A lazy device tensor's
    # shape reads are not stable across engine re-wrapping, so the snapshot is taken once inside a
    # guard; when the snapshot is unavailable the kernel's own validation stays authoritative.
    lse_shape = q_shape = None
    try:
        lse_shape = tuple(int(dim) for dim in softmax_lse.shape)
        q_shape = tuple(int(dim) for dim in q.shape)
    except RuntimeError:
        pass
    if lse_shape is not None:
        if any(dim == 0 for dim in lse_shape):
            raise ValueError(
                "sparse_flash_mla_grad: softmax_lse must be the real forward log-sum-exp tensor; the empty "
                "placeholder returned with return_softmax_lse=False is rejected (the gradient kernel consumes "
                "P = exp(qk - lse) and silently miscomputes the q gradients from it). Run the forward with "
                "return_softmax_lse=True and pass that LSE.")
        if q_shape is not None:
            if layout_q == "BSND" and len(q_shape) == 4:
                if len(lse_shape) != 4 or lse_shape[0] != q_shape[0] or lse_shape[2] != q_shape[1]:
                    raise ValueError(f"sparse_flash_mla_grad: softmax_lse shape {lse_shape} does not match "
                                     f"the BSND query {q_shape} (expected [B, N2, S1, N1/N2]).")
            elif layout_q == "TND" and len(q_shape) == 3:
                if len(lse_shape) != 3 or lse_shape[1] != q_shape[0]:
                    raise ValueError(f"sparse_flash_mla_grad: softmax_lse shape {lse_shape} does not match "
                                     f"the TND query {q_shape} (expected [N2, T1, N1/N2]).")
    head_dim = q.shape[-1] if len(q.shape) > 0 else 1
    outputs = _extension().sparse_flash_mla_grad(
        *required, *optional, layout_q, layout_kv,
        head_dim ** -0.5 if softmax_scale is None else float(softmax_scale),
        1 if cmp_ratio is None else int(cmp_ratio), int(ori_mask_mode), int(cmp_mask_mode),
        int(ori_win_left), int(ori_win_right))
    return tuple(outputs)


def sparse_flash_mla_grad_metadata(num_heads_q, num_heads_kv, head_dim, *, cu_seqlens_q=None, cu_seqlens_ori_kv=None,
                                   cu_seqlens_cmp_kv=None, seqused_q=None, seqused_ori_kv=None,
                                   seqused_cmp_kv=None, cmp_residual_kv=None, ori_topk_length=None,
                                   cmp_topk_length=None, batch_size=None, max_seqlen_q=None, max_seqlen_ori_kv=None,
                                   max_seqlen_cmp_kv=None, ori_topk=None, cmp_topk=None, cmp_ratio=None,
                                   ori_mask_mode=None, cmp_mask_mode=None, ori_win_left=None, ori_win_right=None,
                                   layout_q=None, layout_kv=None, has_ori_kv=None, has_cmp_kv=None):
    r"""Pre-compute the sparse MLA grad scheduler metadata on Ascend.

    The backward operator consumes this fixed-capacity int32 schedule through its ``metadata``
    argument, mirroring the forward planner pairing. The upstream bridge restricts this planner
    to the Ascend950 family (Ascend950/350/960 SoC names); on other SoCs this bridge mirrors the
    upstream behavior and returns an undefined tensor, and the grad operator clears its
    ``metadata`` slot and dispatches without a schedule (the vendored GradMetadata product table
    marks the planner unsupported on A2/A3).

    Args:
        num_heads_q (int): number of query heads ``N1``.
        num_heads_kv (int): number of KV heads ``N2``.
        head_dim (int): attention head dimension ``D``.

    Keyword Args:
        cu_seqlens_q (Tensor, optional): int32 ``[B+1]`` cumulative query lengths. Default: ``None``.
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
        ori_topk (int, optional): sparse SWA TopK count, ``0`` when unused. Default: ``None``.
        cmp_topk (int, optional): CSA TopK count, ``0`` when unused. Default: ``None``.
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
        has_ori_kv (bool, optional): whether the paired grad call passes ``ori_kv``.
            Default: ``None`` (treated as ``True``).
        has_cmp_kv (bool, optional): whether the paired grad call passes ``cmp_kv``.
            Default: ``None`` (treated as ``True``).

    Returns:
        Tensor, int32 ``[1024]`` planner schedule (the upstream fixed capacity).

    Raises:
        TypeError: If a non-tensor is passed where a Tensor (or ``None``) is required, or a layout
            argument is not a str.
        RuntimeError: If the shared bridge or the installed CANN operator is unavailable, or the
            SoC is outside the Ascend950 family.

    Note:
        This planner runs on-device and has no autograd rule. All backward scenario attributes
        must be repeated verbatim so the schedule matches the grad call that consumes it.

    Supported Platforms:
        ``Ascend``
    """
    optional = tuple(_defined_tensor(value, name) for name, value in
                     (("cu_seqlens_q", cu_seqlens_q), ("cu_seqlens_ori_kv", cu_seqlens_ori_kv),
                      ("cu_seqlens_cmp_kv", cu_seqlens_cmp_kv), ("seqused_q", seqused_q),
                      ("seqused_ori_kv", seqused_ori_kv), ("seqused_cmp_kv", seqused_cmp_kv),
                      ("cmp_residual_kv", cmp_residual_kv), ("ori_topk_length", ori_topk_length),
                      ("cmp_topk_length", cmp_topk_length)))
    return _extension().sparse_flash_mla_grad_metadata(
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


__all__ = ["sparse_flash_mla_grad", "sparse_flash_mla_grad_metadata", "OriMaskMode", "CmpMaskMode", "TopkValueMode"]
