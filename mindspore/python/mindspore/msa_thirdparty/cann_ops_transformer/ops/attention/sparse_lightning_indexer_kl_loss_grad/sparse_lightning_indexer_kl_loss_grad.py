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
"""MindSpore bridge for the native CANN SparseLightningIndexerKLLossGrad operator family."""

from mindspore import msadapter as torch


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


def sparse_lightning_indexer_kl_loss_grad_metadata(num_heads_q, num_heads_k, head_dim, *, cu_seqlens_q=None,
                                                   cu_seqlens_k=None, seqused_q=None, seqused_k=None,
                                                   cmp_residual_k=None, batch_size=None, max_seqlen_q=None,
                                                   max_seqlen_k=None, topk=None, layout_q=None, layout_k=None,
                                                   mask_mode=None, cmp_ratio=None):
    r"""Plan the core-split metadata for the SparseLightningIndexerKLLossGrad operator on Ascend.

    The planner precomputes the per-core load balancing schedule that
    ``sparse_lightning_indexer_kl_loss_grad`` consumes through its ``metadata`` argument, so the
    backward kernel does not have to derive the schedule from host arrays inside its own tiling
    stage. Passing ``metadata=None`` to the backward operator is still supported; the schedule is
    then derived internally at the cost of extra host accesses.

    Args:
        num_heads_q (int): Lightning indexer query head count ``N1``.
        num_heads_k (int): Lightning indexer key head count ``N2`` (currently only ``1``).
        head_dim (int): Lightning indexer head dimension ``D`` (currently only ``128``).

    Keyword Args:
        cu_seqlens_q (Tensor, optional): int32 ``[B+1]`` cumulative query lengths; required when
            ``layout_q="TND"``. Default: ``None``.
        cu_seqlens_k (Tensor, optional): int32 ``[B+1]`` cumulative key lengths; required when
            ``layout_k="TND"``. Default: ``None``.
        seqused_q (Tensor, optional): int32 ``[B]`` real query lengths. Default: ``None``.
        seqused_k (Tensor, optional): int32 ``[B]`` real key lengths. Default: ``None``.
        cmp_residual_k (Tensor, optional): int32 ``[B]`` compression residuals; required when
            ``mask_mode=3`` and ``cmp_ratio != 1``. Default: ``None``.
        batch_size (int, optional): batch size ``B``. Default: ``None``.
        max_seqlen_q (int, optional): maximum query length. Default: ``None``.
        max_seqlen_k (int, optional): maximum key length. Default: ``None``.
        topk (int, optional): sparse top-k width ``K``. Default: ``None``.
        layout_q (str, optional): query-side layout, ``"BSND"`` or ``"TND"``. Default: ``None``.
        layout_k (str, optional): key-side layout, ``"BSND"`` or ``"TND"``. Default: ``None``.
        mask_mode (int, optional): mask mode. Default: ``None``.
        cmp_ratio (int, optional): compression ratio, ``1``~``128``. Default: ``None``.

    Returns:
        Tensor, the int32 ``[64]`` planner schedule. On Ascend 950PR/950DT the layout is
        ``[0]`` totalNum, ``[1]`` formerCoreProcessNum, ``[2]`` remainCoreProcessNum, ``[3]``
        remainCoreNum, ``[4]`` usedCoreNum; see the vendored upstream aclnn documentation for the
        per-product field tables.

    Raises:
        TypeError: If a non-tensor is passed where a Tensor (or ``None``) is required.
        RuntimeError: If the shared bridge or the installed CANN operator is unavailable, or the
            native operator rejects chip-specific constraints.

    Note:
        This operator executes on device and has no autograd rule and no graph mode.
        The upstream None-normalization defaults are applied verbatim before dispatch
        (``batch_size``/``max_seqlen_*``/``topk`` default to ``0``, ``layout_*`` to ``"BSND"``,
        ``mask_mode`` to ``0`` and ``cmp_ratio`` to ``1``). Absent optional tensors are dispatched
        as nullptr descriptors; on this CANN build the planner reads its batch from the first
        provided input and misreads a shape-[0] descriptor as "provided with batch 0", so nullptr
        is the only correct absence form even though the upstream torch bridge passes
        empty-tensor placeholders.
        The native operator ships with the CANN built-in ops-transformer component; a Python
        wrapping wheel alone does not supply this kernel. The shared MSAdapter bridge is prebuilt
        with MindSpore and loaded on first use.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import numpy as np
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> from cann_ops_transformer import sparse_lightning_indexer_kl_loss_grad_metadata
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> cu = torch.tensor(np.array([0, 16, 24], dtype=np.int32))
        >>> metadata = sparse_lightning_indexer_kl_loss_grad_metadata(
        ...     64, 1, 128, cu_seqlens_q=cu, cu_seqlens_k=cu, batch_size=2,
        ...     max_seqlen_q=16, max_seqlen_k=16, topk=128,
        ...     layout_q="TND", layout_k="TND", mask_mode=3, cmp_ratio=1)
        >>> print(tuple(metadata.shape))
        (64,)
    """
    optional = tuple(_defined_tensor(value, name) for name, value in
                     (("cu_seqlens_q", cu_seqlens_q), ("cu_seqlens_k", cu_seqlens_k), ("seqused_q", seqused_q),
                      ("seqused_k", seqused_k), ("cmp_residual_k", cmp_residual_k)))
    # Upstream None-normalization, applied verbatim before dispatch.
    batch_size = 0 if batch_size is None else batch_size
    max_seqlen_q = 0 if max_seqlen_q is None else max_seqlen_q
    max_seqlen_k = 0 if max_seqlen_k is None else max_seqlen_k
    topk = 0 if topk is None else topk
    layout_q = "BSND" if layout_q is None else layout_q
    layout_k = "BSND" if layout_k is None else layout_k
    mask_mode = 0 if mask_mode is None else mask_mode
    cmp_ratio = 1 if cmp_ratio is None else cmp_ratio
    _check_layout(layout_q, "layout_q")
    _check_layout(layout_k, "layout_k")
    return _extension().sparse_lightning_indexer_kl_loss_grad_metadata(
        *optional, int(batch_size), int(max_seqlen_q), int(max_seqlen_k), int(num_heads_q), int(num_heads_k),
        int(head_dim), int(topk), layout_q, layout_k, int(mask_mode), int(cmp_ratio))


def sparse_lightning_indexer_kl_loss_grad(q, k, w, sparse_indices, attn_softmax_l1_norm, *, cu_seqlens_q=None,
                                          cu_seqlens_k=None, seqused_q=None, seqused_k=None, cmp_residual_k=None,
                                          metadata=None, layout_q="TND", layout_k="TND", mask_mode=3, cmp_ratio=1):
    r"""Compute the Lightning Indexer KL-loss gradients on Ascend.

    This is the training-stage backward operator of the lightning indexer KL loss: it receives the
    indexer-branch ``q``, ``k``, ``w`` and ``sparse_indices`` together with the target distribution
    ``attn_softmax_l1_norm`` precomputed by the main attention branch, and returns the indexer
    gradients ``dq``, ``dk``, ``dw`` plus the indexer softmax output ``softmax_out`` (usable by a
    subsequent KL-loss computation). The kernel neither recomputes the main-attention softmax nor
    produces the loss itself.

    Args:
        q (Tensor): Lightning indexer query, float16 or bfloat16, ``(B, S1, N1, D)`` (BSND) or
            ``(T1, N1, D)`` (TND).
        k (Tensor): Lightning indexer key, same dtype as ``q``, ``N2 = 1``.
        w (Tensor): float32 indexer logits head weights, ``(B, S1, N1)`` or ``(T1, N1)``.
        sparse_indices (Tensor): int32 per-query top-k key indices, ``(B, S1, N2, K)`` or
            ``(T1, N2, K)``; valid indices are packed from column ``0``, unused trailing slots
            are ``-1``.
        attn_softmax_l1_norm (Tensor): float32 target distribution precomputed by the main
            attention branch, same shape as ``sparse_indices``.

    Keyword Args:
        cu_seqlens_q (Tensor, optional): int32 ``[B+1]`` cumulative query lengths; required when
            ``layout_q="TND"``. Default: ``None``.
        cu_seqlens_k (Tensor, optional): int32 ``[B+1]`` cumulative key lengths; required when
            ``layout_k="TND"``. Default: ``None``.
        seqused_q (Tensor, optional): int32 ``[B]`` real query lengths. Default: ``None``.
        seqused_k (Tensor, optional): int32 ``[B]`` real key lengths. Default: ``None``.
        cmp_residual_k (Tensor, optional): int32 ``[B]`` compression residuals; required when
            ``mask_mode=3`` and ``cmp_ratio != 1``. Default: ``None``.
        metadata (Tensor, optional): int32 ``[64]`` planner schedule from
            ``sparse_lightning_indexer_kl_loss_grad_metadata``. Default: ``None``.
        layout_q (str, optional): query-side layout, ``"BSND"`` or ``"TND"``. Default: ``"TND"``.
        layout_k (str, optional): key-side layout, ``"BSND"`` or ``"TND"``. Default: ``"TND"``.
        mask_mode (int, optional): mask mode; ``0`` (default mask) and ``3`` (right-down causal)
            are supported by the upstream product table. Default: ``3``.
        cmp_ratio (int, optional): compression ratio, ``1``~``128``. Default: ``1``.

    Returns:
        tuple[Tensor, Tensor, Tensor, Tensor], gradients ``dq``, ``dk``, ``dw`` and the indexer
        softmax output ``softmax_out``, each following its input template's shape and dtype.

    Raises:
        TypeError: If a non-tensor is passed where a Tensor (or ``None``) is required.
        RuntimeError: If the shared bridge or the installed CANN operator is unavailable, or the
            native operator rejects chip-specific constraints.

    Note:
        Only Ascend PyNative raw backward execution is provided; this gradient stage has no
        autograd rule of its own and higher-order gradients are not covered.
        The operator ships with the CANN built-in ops-transformer component; a Python wrapping
        wheel alone does not supply the kernel. The shared MSAdapter bridge is prebuilt with
        MindSpore and loaded on first use.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import numpy as np
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> from cann_ops_transformer import sparse_lightning_indexer_kl_loss_grad, \
        ...     sparse_lightning_indexer_kl_loss_grad_metadata
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> t_q, t_kv, n, d, topk = 16, 16, 1, 128, 128
        >>> cu = torch.tensor(np.array([0, t_q], dtype=np.int32))
        >>> q = torch.randn((t_q, n, d), dtype=torch.float16)
        >>> k = torch.randn((t_kv, n, d), dtype=torch.float16)
        >>> w = torch.randn((t_q, n), dtype=torch.float32)
        >>> idx = torch.zeros((t_q, 1, topk), dtype=torch.int32)
        >>> l1 = torch.rand((t_q, 1, topk), dtype=torch.float32)
        >>> metadata = sparse_lightning_indexer_kl_loss_grad_metadata(
        ...     n, 1, d, cu_seqlens_q=cu, cu_seqlens_k=cu, batch_size=1,
        ...     max_seqlen_q=t_q, max_seqlen_k=t_kv, topk=topk,
        ...     layout_q="TND", layout_k="TND", mask_mode=3, cmp_ratio=1)
        >>> dq, dk, dw, softmax_out = sparse_lightning_indexer_kl_loss_grad(
        ...     q, k, w, idx, l1, cu_seqlens_q=cu, cu_seqlens_k=cu, metadata=metadata,
        ...     layout_q="TND", layout_k="TND", mask_mode=3, cmp_ratio=1)
        >>> print(tuple(dq.shape), tuple(dw.shape), tuple(softmax_out.shape))
        (16, 1, 128) (16, 1) (16, 1, 128)
    """
    required = (_defined_tensor(q, "q"), _defined_tensor(k, "k"), _defined_tensor(w, "w"),
                _defined_tensor(sparse_indices, "sparse_indices"),
                _defined_tensor(attn_softmax_l1_norm, "attn_softmax_l1_norm"))
    optional = tuple(_defined_tensor(value, name) for name, value in
                     (("cu_seqlens_q", cu_seqlens_q), ("cu_seqlens_k", cu_seqlens_k), ("seqused_q", seqused_q),
                      ("seqused_k", seqused_k), ("cmp_residual_k", cmp_residual_k), ("metadata", metadata)))
    _check_layout(layout_q, "layout_q")
    _check_layout(layout_k, "layout_k")
    outputs = _extension().sparse_lightning_indexer_kl_loss_grad(
        *required, *optional, layout_q, layout_k, int(mask_mode), int(cmp_ratio))
    return tuple(outputs)


__all__ = ["sparse_lightning_indexer_kl_loss_grad", "sparse_lightning_indexer_kl_loss_grad_metadata"]
