"""Ascend PyNative implementation of the CANN pooled key selector."""


def _sequence_inputs(device, tail, seq_q, seq_k):
    """Use host arrays only if all three value-dependent inputs live on the host."""
    values = (tail, seq_q, seq_k)
    if all(x is None or str(x.device).lower().startswith("cpu") for x in values):
        host = [None if x is None else x.asnumpy().astype("int64", copy=False).reshape(-1).tolist()
                for x in values]
        return [None] * 3, host
    return [None if x is None else x.long().to(device).contiguous() for x in values], [None] * 3


def _page_stride(tensor, layout, name):
    """Only the leading dimension of a paged block may include padding."""
    if tensor is None or tensor.is_contiguous():
        return -1
    if layout != "PA_BBND":
        raise RuntimeError(f"Non-contiguous {name} requires layout_k='PA_BBND'.")
    stride = tensor.stride()
    expected = 1
    for axis in range(len(stride) - 1, 0, -1):
        if stride[axis] != expected:
            raise RuntimeError(f"{name} must be contiguous on axis {axis}.")
        expected *= tensor.shape[axis]
    if stride[0] <= 0 or (name == "pool_key" and stride[0] < expected):
        raise RuntimeError(f"Invalid {name} page stride {stride[0]}.")
    return stride[0]


def _check_scales(mode, query, key, q_scale, k_scale):
    """Match the FP8 and two-byte packed MX scale contracts of the operator."""
    if mode not in (0, 1):
        if q_scale is not None or k_scale is not None:
            raise RuntimeError("Unquantized pool_key_indexer does not accept descales.")
        return
    import mindspore as ms

    if q_scale is None or k_scale is None:
        raise RuntimeError("Quantized pool_key_indexer requires both q_descale and k_descale.")
    if query.dtype != ms.float8_e4m3fn or key.dtype != ms.float8_e4m3fn:
        raise RuntimeError("Quantized query and pool_key must have dtype float8_e4m3fn.")
    scale_type = ms.float32 if mode == 0 else ms.float8_e8m0fnu
    for scale in (q_scale, k_scale):
        if scale.dtype != scale_type:
            raise RuntimeError(f"Expected {scale_type} descales for quant_mode={mode}.")
        if mode == 1 and scale.storage_offset() % 2:
            raise RuntimeError("E8M0 descales require two-element alignment.")


def pool_key_indexer(query, pool_key, weights, pool_tail_k, *, actual_seq_q=None, actual_seq_k=None,
                     block_table=None, q_descale=None, k_descale=None, layout_q="BSND", layout_k="BSND",
                     topk=2048, pool_size=16, mask_mode=3, quant_mode=-1, return_value=False):
    """Select key pools and expand their indices to token positions for Ascend PyNative inference.

    Each query selects topk // pool_size full pools by weighted, rectified dot product.
    The indices include space for the remaining tokens in the last, incomplete pool.

    Note:
        Requires CANN with aclnnPoolKeyIndexer. Sequence inputs use host arrays when all are on CPU.
        If any is on the NPU, the caller must supply valid lengths and tail counts on the device path.

    Args:
        query (Tensor): FP16 or BF16 vectors of shape (B, S, N, 128) or (T, N, 128).
            Quantized queries and keys use float8_e4m3fn on Ascend 950.
        pool_key (Tensor): Pooled keys with one key head, optionally in paged storage.
        weights (Tensor): Per-query head weights, shaped like query without the last axis.
        pool_tail_k (Tensor): Tail token counts for each batch, in [0, pool_size).

    Keyword Args:
        actual_seq_q (Tensor, optional): Required cumulative query lengths for TND. Default: ``None``.
        actual_seq_k (Tensor, optional): Required cumulative lengths for TND or valid lengths for paged keys.
            Default: ``None``.
        block_table (Tensor, optional): Required int32 page mapping for PA_BBND. Default: ``None``.
        q_descale (Tensor, optional): FP32 per-head scales shaped like query without its last axis.
            For MXFP8, append (2, 2) and use float8_e8m0fnu. Default: ``None``.
        k_descale (Tensor, optional): As for q_descale, using the pooled key shape. Default: ``None``.
        layout_q (str, optional): BSND (default) or TND.
        layout_k (str, optional): BSND (default), TND or PA_BBND.
        topk (int, optional): Number of tokens in the selected full pools. Defaults to 2048.
        pool_size (int, optional): Tokens per pool. Must divide topk. Defaults to 16.
        mask_mode (int, optional): 0 for no mask or 3 for right-down causal masking (default).
        quant_mode (int, optional): -1 for FP16/BF16 (default), 0 for FP8 or 1 for MXFP8 on Ascend 950.
        return_value (bool, optional): Return the selected pool scores. Defaults to False.

    Returns:
        Tuple of two tensors with leading dimensions (B, S) or (T,).

        1. Int32 token indices with final dimension topk + pool_size - 1.
        2. Float32 scores with final dimension topk // pool_size, or shape (0,) if return_value=False.

    Raises:
        RuntimeError: For empty required tensors, invalid pool sizes or scales, or an unavailable native API.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import msadapter as torch
        >>> from cann_ops_transformer import pool_key_indexer
        >>> q = torch.randn(2, 64, 8, 128, dtype=torch.float16).npu()
        >>> k = torch.randn(2, 256, 1, 128, dtype=torch.float16).npu()
        >>> w = torch.randn(2, 64, 8, dtype=torch.float16).npu()
        >>> tail = torch.tensor([0, 8], dtype=torch.int64, device="cpu")
        >>> idx, scores = pool_key_indexer(q, k, w, tail, topk=128, return_value=True)
        >>> print(tuple(idx.shape), tuple(scores.shape))
        (2, 64, 143) (2, 64, 8)
    """
    from mindspore.msa_thirdparty._extension import load_extension

    if any(x.numel() == 0 for x in (query, pool_key, weights, pool_tail_k)):
        raise RuntimeError("query, pool_key, weights and pool_tail_k must be nonempty.")
    if topk <= 0 or pool_size <= 0 or topk % pool_size:
        raise RuntimeError("topk and pool_size must be positive and topk must be divisible by pool_size.")
    _check_scales(quant_mode, query, pool_key, q_descale, k_descale)
    key_stride = _page_stride(pool_key, layout_k, "pool_key")
    scale_stride = _page_stride(k_descale, layout_k, "k_descale")
    device, host = _sequence_inputs(query.device, pool_tail_k, actual_seq_q, actual_seq_k)
    inputs = [query, pool_key, weights, *device, block_table, q_descale, k_descale]
    return load_extension().cann_ops_transformer.pool_key_indexer(
        inputs, host, layout_q, layout_k, topk, pool_size, mask_mode, quant_mode, return_value,
        key_stride, scale_stride)
