"""MindSpore bridge for the CANN LightningIndexer V2 top-k selector."""


def _layout(value, name):
    value = "BSND" if value is None else value
    if value not in ("BSND", "TND"):
        raise ValueError(f"lightning_indexer: {name} must be 'BSND' or 'TND', got {value!r}")
    return value


def lightning_indexer(q, k, w, topk, *, cu_seqlens_q=None, cu_seqlens_k=None, seqused_q=None, seqused_k=None,
                     cmp_residual_k=None, block_table=None, output_idx_offset=None, metadata=None, max_seqlen_q=-1,
                     layout_q="BSND", layout_k="BSND", mask_mode=0, cmp_ratio=1, return_value=0):
    r"""Return the top-k key positions for every query token.

    Scores are :math:`(w \cdot [1]_{1 \times S_k}) \odot \mathrm{ReLU}(q k^{T})`,
    and the top ``topk`` positions per token are returned as indices with their
    values.

    Note:
        Only Ascend PyNative forward execution is supported. This is an inference
        stage without an autograd rule. On Atlas A2/A3 the frozen tiling accepts a
        missing ``metadata``; Ascend 950 requires the int32 tensor produced by
        ``cann_ops_transformer.lightning_indexer_metadata``. Its element count is
        fixed by the installed provider (the tiling's metadata-size check and
        ``LI_METADATA_SIZE`` in the CANN wrapper); use the value the companion
        operator returns rather than a hard-coded length. A CANN release whose
        component libraries export ``aclnnLightningIndexerV2`` is required; the
        ``cann_ops_transformer`` Python wheel alone does not supply the kernel.
        Graph (TorchAir) mode and the A5/ascend950 path are not verified here.

    Args:
        q (Tensor): float16 or bfloat16 queries. ``layout_q='BSND'`` gives
            :math:`(B, S_1, N_1, D)`; ``layout_q='TND'`` gives :math:`(T_1, N_1, D)`.
        k (Tensor): float16 or bfloat16 keys with the same dtype as `q`. BSND
            gives :math:`(B, S_2, N_2, D)`, TND gives :math:`(T_2, N_2, D)`, and
            ``layout_k='PA_BBND'`` gives :math:`(block\\_num, block\\_size, N_2, D)`.
        w (Tensor): float32 weights of shape :math:`(B, S_1, N_1)` or :math:`(T_1, N_1)`.
        topk (int): Number of key positions kept per query token.

    Keyword Args:
        cu_seqlens_q (Tensor, optional): int32 prefix sums of query lengths, required
            for ``layout_q='TND'``. Default: ``None``.
        cu_seqlens_k (Tensor, optional): int32 prefix sums of key lengths, required
            for ``layout_k='TND'``. Default: ``None``.
        seqused_q (Tensor, optional): int32 real query length per batch. Default: ``None``.
        seqused_k (Tensor, optional): int32 real key length per batch. Default: ``None``.
        cmp_residual_k (Tensor, optional): int32 key remainder per batch for compressed
            keys. Default: ``None``.
        block_table (Tensor, optional): int32 paged-attention block map. Default: ``None``.
        output_idx_offset (Tensor, optional): int32 offset added to the returned indices.
            Default: ``None``.
        metadata (Tensor, optional): int32 scheduling metadata from
            ``lightning_indexer_metadata``. It is mandatory on Ascend 950 and accepted as an
            optional int32 tensor on Atlas A2/A3; its length must match the installed
            provider's metadata size. Default: ``None``.
        max_seqlen_q (int, optional): Maximum query length, ``-1`` for any length. Default: ``-1``.
        layout_q (str, optional): ``"BSND"`` or ``"TND"``. Default: ``"BSND"``.
        layout_k (str, optional): ``"BSND"``, ``"TND"`` or ``"PA_BBND"``. Default: ``"BSND"``.
        mask_mode (int, optional): ``0`` for no mask, ``3`` for the right-down causal mask. Default: ``0``.
        cmp_ratio (int, optional): Key compression ratio in ``[1, 128]``. Default: ``1``.
        return_value (int, optional): ``1`` also returns the matching values, ``0`` returns an empty
            float32 tensor for the values. Default: ``0``.

    Returns:
        Tuple of two Tensor. ``sparse_indices`` is int32 and ``sparse_values`` is float32; their
        shape is :math:`(B, S_1, N_2, topk)` for BSND and :math:`(T_1, N_2, topk)` for TND,
        except that ``sparse_values`` is empty when ``return_value`` is ``0``.

    Raises:
        ValueError: If a layout is not supported, the key layout is not ``PA_BBND`` while
            it differs from ``layout_q``, or ``topk`` is not positive.
        RuntimeError: If a Tensor is undefined or the native operator is unavailable or
            rejects the descriptors.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> from cann_ops_transformer.ops import lightning_indexer
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> q = torch.zeros((2, 64, 16, 128), dtype=torch.float16)
        >>> k = torch.zeros((2, 130, 1, 128), dtype=torch.float16)
        >>> w = torch.zeros((2, 64, 16), dtype=torch.float32)
        >>> indices, values = lightning_indexer(q, k, w, 32)
        >>> print(indices.shape, values.shape)
        (2, 64, 1, 32) (0,)
        >>> indices, values = lightning_indexer(q, k, w, 32, return_value=1)
        >>> print(indices.shape, values.shape)
        (2, 64, 1, 32) (2, 64, 1, 32)
    """
    from mindspore.msa_thirdparty._extension import load_extension

    layout_q = _layout(layout_q, "layout_q")
    layout_k = "BSND" if layout_k is None else layout_k
    if layout_k not in ("BSND", "TND", "PA_BBND"):
        raise ValueError(f"lightning_indexer: layout_k must be 'BSND', 'TND' or 'PA_BBND', got {layout_k!r}")
    if layout_k not in ("PA_BBND", layout_q):
        raise ValueError("lightning_indexer: layout_q and layout_k must match unless layout_k is 'PA_BBND'")
    if int(topk) <= 0:
        raise ValueError(f"lightning_indexer: topk must be positive, got {topk!r}")
    return load_extension().cann_ops_transformer.lightning_indexer(
        q, k, w, int(topk), cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, cmp_residual_k, block_table,
        output_idx_offset, metadata, layout_q, layout_k, int(mask_mode), int(cmp_ratio), int(return_value),
        int(max_seqlen_q))


__all__ = ["lightning_indexer"]
