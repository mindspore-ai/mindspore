"""MindSpore bridge for the AscendC GDN backward dhu stage."""


def _host_ints(values):
    if values is None:
        return None
    if hasattr(values, "asnumpy"):
        values = values.asnumpy().reshape(-1).tolist()
    return [int(value) for value in values]


def chunk_gated_delta_rule_bwd_dhu(q, k, w, d_o, dv, scale, chunk_size, *, g=None, gK=None, h0=None, dht=None,
                                  cu_seqlens=None, chunk_indices=None, use_exp2=False, transpose_state_layout=False):
    r"""Backward-scan hidden-state gradients over gated delta rule chunks.

    Walks the chunks in reverse time order and produces the per-chunk hidden-state
    gradient, the gradient of the initial state and the value gradient with the
    hidden-state contribution folded in.

    Note:
        Only Ascend PyNative execution is supported. This raw backward stage has
        no autograd rule of its own; the remaining GDN backward stages are separate
        APIs. A compatible upstream fla_npu OPP must be on ``ASCEND_CUSTOM_OPP_PATH``
        before MindSpore initializes. The shared C++ bridge is prebuilt with
        MindSpore and loaded on first use.

    Args:
        q (Tensor): Query, shape :math:`(B, HK, T, 128)`.
        k (Tensor): Key with the same shape and dtype as ``q``.
        w (Tensor): Decay weights, shape :math:`(B, HV, T, 128)`.
        d_o (Tensor): Gradient of the forward output, shape :math:`(B, HV, T, V)`.
        dv (Tensor): Upstream value gradient, shape :math:`(B, HV, T, V)`.
        scale (float): Scaling factor, normally :math:`1/\sqrt{128}`.
        chunk_size (int): Chunk length, either 64 or 128.

    Keyword Args:
        g (Tensor, optional): Log-domain gate, shape :math:`(B, HV, T)`. Exactly
            one of ``g`` and ``gK`` must be given. Default: ``None``.
        gK (Tensor, optional): Key-wise gate, shape :math:`(B, HV, T, 128)`, which
            requires ``use_exp2=True``. Default: ``None``.
        h0 (Tensor, optional): Initial state, shape :math:`(N, HV, K, V)` or
            :math:`(N, HV, V, K)` when ``transpose_state_layout`` is true. The
            initial-state gradient is only produced when it is supplied.
            Default: ``None``.
        dht (Tensor, optional): Gradient of the final state, with the same layout
            as ``h0``. Default: ``None``.
        cu_seqlens (Union[list[int], tuple[int], Tensor, None], optional): Variable-length
            offsets, strictly increasing from 0 to T. Requires B = 1. Default: ``None``.
        chunk_indices (Union[list[int], tuple[int], Tensor, None], optional): Flattened
            canonical (sequence_id, local_chunk_id) pairs. Must be supplied together
            with ``cu_seqlens``; omitting it while passing ``cu_seqlens`` is rejected
            by the operator, exactly as the upstream API does. Default: ``None``.
        use_exp2 (bool, optional): Whether the gate is applied in the exp2 domain.
            Must be true when ``gK`` is supplied. Default: ``False``.
        transpose_state_layout (bool, optional): Whether the last two state axes
            are [V, K] instead of [K, V]. It affects ``h0``, ``dht`` and the returned
            initial-state gradient only. Default: ``False``.

    Returns:
        tuple: ``(dh, dh0, dv2)`` where ``dh`` is the per-chunk hidden-state gradient
        with shape :math:`(B, NT, HV, K, V)`, ``dh0`` is the initial-state gradient
        or ``None`` when ``h0`` was omitted, and ``dv2`` is the value gradient with
        shape :math:`(B, HV, T, V)`.

    Raises:
        RuntimeError: If neither or both gates are supplied, ``gK`` is used without
        ``use_exp2``, the ranks or ``chunk_size`` are invalid, or the OPP is
        unavailable or rejects the input descriptors.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import numpy as np
        >>> import mindspore as ms
        >>> from fla_npu.ops.ascendc import chunk_gated_delta_rule_bwd_dhu
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> q = ms.Tensor(np.zeros((1, 2, 64, 128), np.float32), ms.bfloat16)
        >>> w = ms.Tensor(np.zeros((1, 2, 64, 128), np.float32), ms.bfloat16)
        >>> o = ms.Tensor(np.zeros((1, 2, 64, 128), np.float32), ms.bfloat16)
        >>> g = ms.Tensor(np.zeros((1, 2, 64), np.float32), ms.float32)
        >>> dh, dh0, dv2 = chunk_gated_delta_rule_bwd_dhu(
        ...     q, q, w, o, o, 0.088, 64, g=g)
        >>> print(dh.shape, dv2.shape)  # (1, 1, 2, 128, 128) (1, 2, 64, 128)
    """
    from mindspore.msa_thirdparty._extension import load_extension

    cu_seqlens = _host_ints(cu_seqlens)
    chunk_indices = _host_ints(chunk_indices)
    extension = load_extension().fla_npu
    if h0 is None:
        dh, dv2 = extension.chunk_gated_delta_rule_bwd_dhu(
            q, k, w, d_o, dv, g, gK, dht, cu_seqlens, chunk_indices, float(scale), int(chunk_size),
            bool(use_exp2), bool(transpose_state_layout)
        )
        return dh, None, dv2
    return extension.chunk_gated_delta_rule_bwd_dhu_with_h0(
        q, k, w, d_o, dv, g, gK, h0, dht, cu_seqlens, chunk_indices, float(scale), int(chunk_size),
        bool(use_exp2), bool(transpose_state_layout)
    )


npu_chunk_gated_delta_rule_bwd_dhu = chunk_gated_delta_rule_bwd_dhu

__all__ = ["chunk_gated_delta_rule_bwd_dhu", "npu_chunk_gated_delta_rule_bwd_dhu"]
