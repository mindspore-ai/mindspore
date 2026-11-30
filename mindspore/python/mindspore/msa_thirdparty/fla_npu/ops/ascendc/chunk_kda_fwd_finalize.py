"""MindSpore bridge for the AscendC KDA forward finalize stage."""


def _host_ints(values):
    if values is None:
        return None
    if hasattr(values, "asnumpy"):
        values = values.asnumpy().reshape(-1).tolist()
    return list(values)


def chunk_kda_fwd_finalize(qg_scaled, aqk, v_new, h, *, output_layout="BSND", state_v_first=False,
                           cu_seqlens=None, chunk_indices=None):
    r"""Finalize KDA chunks using the installed AscendC OPP.

    Each chunk computes :math:`O = Q_g H + A_{qk} V_{new}`. The chunk size
    is 64 and the key/value dimensions are 128.

    Note:
        Only Ascend PyNative execution is supported. This raw forward stage
        has no autograd rule; KDA backward stages are separate APIs.
        A compatible upstream fla_npu OPP must be on ``ASCEND_CUSTOM_OPP_PATH``
        before MindSpore initializes. The shared C++ bridge is prebuilt with
        MindSpore and loaded on first use.

    Args:
        qg_scaled (Tensor): BF16 scaled queries, shape :math:`(B, H, T, 128)`
            or :math:`(H, T, 128)` for packed inputs.
        aqk (Tensor): BF16 chunk attention, with the same leading dimensions
            as ``qg_scaled`` and last dimension 64.
        v_new (Tensor): BF16 values, shape :math:`(B, H, T, 128)`.
            Packed inputs also accept :math:`(H, T, 128)`.
        h (Tensor): BF16 chunk-major states, shape :math:`(B, C, H, 128, 128)`.
            ``C`` is the number of chunks per batch, or across packed sequences.

    Keyword Args:
        output_layout (str, optional): ``"BSND"`` or ``"BNSD"`` for batched
            queries, ``"TND"`` or ``"NTD"`` for packed queries. Default: ``"BSND"``.
        state_v_first (bool, optional): Whether the last two state axes are
            [V, K] instead of [K, V]. Default: ``False``.
        cu_seqlens (Union[list[int], tuple[int], Tensor, None], optional):
            Strictly increasing sequence offsets, starting at 0 and ending
            at T. Variable-length inputs require B = 1. Default: ``None``.
        chunk_indices (Union[list[int], tuple[int], Tensor, None], optional):
            Flattened canonical (sequence_id, local_chunk_id) pairs. Derived
            from ``cu_seqlens`` when omitted. Default: ``None``.

    Returns:
        Tensor, BF16 output with shape :math:`(B, T, H, 128)`,
        :math:`(B, H, T, 128)`, :math:`(T, H, 128)` or :math:`(H, T, 128)`
        for BSND, BNSD, TND or NTD respectively.

    Raises:
        RuntimeError: If ``output_layout`` is invalid, the query rank does not match it,
            or the OPP is unavailable or rejects the input descriptors.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import numpy as np
        >>> import mindspore as ms
        >>> from fla_npu.ops.ascendc import chunk_kda_fwd_finalize
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> q = ms.Tensor(np.zeros((1, 1, 64, 128), np.float32), ms.bfloat16)
        >>> a = ms.Tensor(np.zeros((1, 1, 64, 64), np.float32), ms.bfloat16)
        >>> h = ms.Tensor(np.zeros((1, 1, 1, 128, 128), np.float32), ms.bfloat16)
        >>> out = chunk_kda_fwd_finalize(q, a, q, h)
        >>> print(out.shape)
        (1, 64, 1, 128)
    """
    from mindspore.msa_thirdparty._extension import load_extension

    cu_seqlens = _host_ints(cu_seqlens)
    chunk_indices = _host_ints(chunk_indices)
    if cu_seqlens and not chunk_indices:
        chunk_indices = [
            value
            for sequence, (start, end) in enumerate(zip(cu_seqlens, cu_seqlens[1:]))
            for chunk in range((end - start + 63) // 64)
            for value in (sequence, chunk)
        ]
    return load_extension().fla_npu.chunk_kda_fwd_finalize(
        qg_scaled, aqk, v_new, h, output_layout, bool(state_v_first), cu_seqlens, chunk_indices
    )


npu_chunk_kda_fwd_finalize = chunk_kda_fwd_finalize

__all__ = ["chunk_kda_fwd_finalize", "npu_chunk_kda_fwd_finalize"]
