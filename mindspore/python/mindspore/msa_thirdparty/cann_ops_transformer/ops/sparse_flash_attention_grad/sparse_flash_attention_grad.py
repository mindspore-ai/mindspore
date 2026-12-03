"""MindSpore bridge for the native CANN SparseFlashAttentionGrad backward."""


def sparse_flash_attention_grad(query, key, value, sparse_indices, d_out, out, softmax_max, softmax_sum,
                                sinks=None, scale_value=1.0, sparse_block_size=1, *, query_rope=None,
                                key_rope=None, actual_seq_qlen=None, actual_seq_kvlen=None, layout="BSND",
                                sparse_mode=3, win_left=9223372036854775807, win_right=9223372036854775807,
                                attention_mode=0):
    r"""Compute the SparseFlashAttention backward through the native CANN kernel.

    Note:
        Supports Ascend PyNative backward execution only. This raw backward
        compute has no autograd rule of its own and no graph-mode converter;
        upstream rejects graph execution. Requires a CANN ops-transformer
        component exporting ``aclnnSparseFlashAttentionGradV2``; the
        ``cann_ops_transformer`` Python wheel alone is insufficient. The shared
        MSAdapter bridge is prebuilt with MindSpore.
        ``D`` is fixed at 512 and the optional rope ``Dr`` at 64. On A2 the
        kernel is the MLA form, so ``out``/``softmax_max``/``softmax_sum`` must
        come from a real forward run rather than a placeholder cache.
        The ``sinks``/``d_sinks`` pair is Ascend950-only.

    Args:
        query (Tensor): Query of shape ``(B, S1, N1, D)`` or ``(T1, N1, D)``.
            Float16 or bfloat16.
        key (Tensor): Key of shape ``(B, S2, N2, D)`` or ``(T2, N2, D)``, same dtype as `query`.
            `N2` is 1.
        value (Tensor): Value with the same shape and dtype as `key`. Passing
            ``None`` enables KV merge, internally treating value as key.
        sparse_indices (Tensor): Top-k indices, int32, shape ``(B, S1, N2, K)`` or
            ``(T1, N2, K)``.
        d_out (Tensor): Gradient of the forward output, same shape and dtype as `query`.
        out (Tensor): Forward output, same shape and dtype as `query`.
        softmax_max (Tensor): Forward softmax max, float32, shape ``(B, N2, S1, G)``
            or ``(N2, T1, G)`` with ``G = N1 / N2``.
        softmax_sum (Tensor): Forward softmax sum, float32, same shape as `softmax_max`.

    Keyword Args:
        sinks (Tensor, optional): Learnable OSS sink, float32, shape ``(N1,)``.
            Ascend950 only; omit it on A2/A3. Default: ``None``.
        scale_value (float, optional): Scaling factor applied to ``query @ key``.
            Default: ``1.0``.
        sparse_block_size (int, optional): Selected block size, one of
            ``{1, 8, 16, 32, 64}`` on A2/A3 and ``1`` on Ascend950. Default: ``1``.
        query_rope (Tensor, optional): MLA rope query, ``(B, S1, N1, Dr)`` or
            ``(T1, N1, Dr)`` with ``Dr=64``. Default: ``None``.
        key_rope (Tensor, optional): MLA rope key, ``(B, S2, N2, Dr)`` or
            ``(T2, N2, Dr)``. Default: ``None``.
        actual_seq_qlen (Tensor, optional): Valid query tokens per batch, int32,
            shape ``(B,)``, used by the TND layout. Default: ``None``.
        actual_seq_kvlen (Tensor, optional): Valid key/value tokens per batch, int32,
            shape ``(B,)``, used by the TND layout. Default: ``None``.
        layout (str, optional): ``"BSND"`` or ``"TND"``. Default: ``"BSND"``.
        sparse_mode (int, optional): Sparse mask mode, ``0`` or ``3``. Default: ``3``.
        win_left (int, optional): Left sliding-window start. Default: int64 max.
        win_right (int, optional): Right sliding-window end. Default: int64 max.
        attention_mode (int, optional): Accepted placeholder that is not forwarded
            by the upstream bridge. Default: ``0``.

    Returns:
        Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]: ``dq``, ``dk``,
        ``dv``, ``dq_rope``, ``dk_rope`` and ``d_sinks``. Optional inputs that
        were not supplied return empty (shape ``[0]``) placeholders; KV merge
        returns an empty ``dv`` and puts ``dK + dV`` into ``dk``.

    Raises:
        TypeError: If an argument cannot be converted to the required native type.
        RuntimeError: If `query` is undefined, the dtype/layout/block size is invalid,
            or the native operator is unavailable or rejects the input.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> from cann_ops_transformer.ops import sparse_flash_attention_grad
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> q = torch.zeros((1, 1, 16, 512), dtype=torch.bfloat16)
        >>> k = torch.zeros((1, 2048, 1, 512), dtype=torch.bfloat16)
        >>> idx = torch.zeros((1, 1, 1, 2048), dtype=torch.int32)
        >>> dq, dk, dv, _, _, _ = sparse_flash_attention_grad(
        ...     q, k, k, idx, q, q, torch.zeros((1, 1, 1, 16), dtype=torch.float32),
        ...     torch.zeros((1, 1, 1, 16), dtype=torch.float32), scale_value=0.044194)
        >>> print(dq.shape, dk.shape, dv.shape)
        (1, 1, 16, 512) (1, 2048, 1, 512) (1, 2048, 1, 512)
    """
    # attention_mode is deliberately not forwarded: the upstream bridge drops it.
    del attention_mode
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().cann_ops_transformer.sparse_flash_attention_grad(
        query, key, value, sparse_indices, d_out, out, softmax_max, softmax_sum, sinks, scale_value,
        sparse_block_size, query_rope, key_rope, actual_seq_qlen, actual_seq_kvlen, layout, sparse_mode,
        win_left, win_right)


__all__ = ["sparse_flash_attention_grad"]
