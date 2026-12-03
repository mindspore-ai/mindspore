"""MindSpore bridge for the AscendC KDA forward prepare stage."""

CHUNK_SIZE = 64


def _host_ints(values):
    if values is None:
        return None
    if hasattr(values, "asnumpy"):
        values = values.asnumpy().reshape(-1).tolist()
    return list(values)


def _canonical_chunk_indices(cu_seqlens, chunk_size):
    return [
        value
        for sequence, (start, end) in enumerate(zip(cu_seqlens, cu_seqlens[1:]))
        for chunk in range((end - start + chunk_size - 1) // chunk_size)
        for value in (sequence, chunk)
    ]


def chunk_kda_fwd_prepare(q, k, v, g, beta, scale, chunk_size=64, *, layout="BSND", cu_seqlens=None,
                          chunk_indices=None, safe_gate=False, lower_bound=None, use_gate_in_kernel=False,
                          A_log=None, dt_bias=None, epsilon=1e-6, use_qk_l2norm_in_kernel=False,
                          use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False, use_exp2=True,
                          backward_mode="save"):
    r"""Prepare KDA chunks using the installed AscendC OPP.

    The operator normalizes queries/keys, builds gate prefixes, prepares the
    in-chunk triangular system and performs the post-WU products. It owns the
    prepare boundary only: chunk state propagation and the final attention
    output are the separate ``chunk_kda_fwd_finalize`` stage.

    Note:
        Only Ascend PyNative execution is supported. This raw forward stage has
        no autograd rule; KDA backward stages are separate APIs. A compatible
        upstream fla_npu OPP must be on ``ASCEND_CUSTOM_OPP_PATH`` before
        MindSpore initializes. The shared C++ bridge is prebuilt with MindSpore
        and loaded on first use.

    Args:
        q (Tensor): BF16 queries, shape :math:`(B, HK, T, 128)` for BNSD,
            :math:`(B, T, HK, 128)` for BSND, :math:`(HK, T, 128)` for NTD or
            :math:`(T, HK, 128)` for TND.
        k (Tensor): BF16 keys, same shape as ``q``.
        v (Tensor): BF16 values with the value head count ``HV``.
        g (Tensor): BF16 or FP32 gate input following the same layout with
            last dimension 128.
        beta (Tensor): BF16 or FP32 beta following the same layout without the
            head dimension.
        scale (float): Query scaling factor.

    Keyword Args:
        chunk_size (int, optional): Must be 64. Default: ``64``.
        layout (str, optional): ``"BNSD"`` or ``"BSND"`` for rank-4 inputs,
            ``"NTD"`` or ``"TND"`` for packed rank-3 inputs. Default: ``"BSND"``.
        cu_seqlens (Union[list[int], tuple[int], Tensor, None], optional):
            Non-decreasing sequence offsets starting at 0 and ending at T.
            Rank-4 variable-length inputs require B = 1. Default: ``None``.
        chunk_indices (Union[list[int], tuple[int], Tensor, None], optional):
            Canonical flattened (sequence_id, local_chunk_id) pairs. Derived
            from ``cu_seqlens`` when omitted. Default: ``None``.
        safe_gate (bool, optional): Use the bounded safe-gate form. Requires
            ``use_gate_in_kernel=True``. Default: ``False``.
        lower_bound (Union[float, None], optional): Lower clamp bound for the
            safe gate; -5.0 when omitted. Default: ``None``.
        use_gate_in_kernel (bool, optional): Compute the gate inside the
            kernel, which requires ``A_log``. Default: ``False``.
        A_log (Union[Tensor, None], optional): FP32 gate log-scale of shape
            :math:`(HV,)`. Default: ``None``.
        dt_bias (Union[Tensor, None], optional): FP32 flattened bias of shape
            :math:`(HV \times 128,)`. Default: ``None``.
        epsilon (float, optional): Reciprocal-square-root stabilizer. Default: ``1e-6``.
        use_qk_l2norm_in_kernel (bool, optional): Normalize q/k inside the
            kernel. Default: ``False``.
        use_beta_sigmoid_in_kernel (bool, optional): Apply the beta sigmoid
            inside the kernel. Default: ``False``.
        allow_neg_eigval (bool, optional): Double the sigmoid beta; requires
            ``use_beta_sigmoid_in_kernel=True``. Default: ``False``.
        use_exp2 (bool, optional): Select the base-2 exponent domain. Default: ``True``.
        backward_mode (str, optional): Which of the thirteen output slots are
            written: ``"none"``, ``"forward"``, ``"recompute"`` or ``"save"``.
            Default: ``"save"``.

    Returns:
        tuple of 13 slots in the fixed order
        ``(gk, Aqk, Akk, w, u, qg, kg, qg_scaled, q_hat, k_hat, q_rstd,
        k_rstd, beta_eff)``. Slots not selected by ``backward_mode`` are
        ``None``; shapes are always head-major regardless of ``layout``.

    Raises:
        ValueError: If ``layout`` is unknown or its rank does not match the
            inputs, ``chunk_indices`` is given without ``cu_seqlens``, or the
            selected output slots are not one of the four legal sets.
        RuntimeError: If the OPP is unavailable or rejects the descriptors.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import numpy as np
        >>> import mindspore as ms
        >>> from fla_npu.ops.ascendc import chunk_kda_fwd_prepare
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> q = ms.Tensor(np.zeros((1, 1, 64, 128), np.float32), ms.bfloat16)
        >>> beta = ms.Tensor(np.zeros((1, 1, 64), np.float32), ms.bfloat16)
        >>> outs = chunk_kda_fwd_prepare(q, q, q, q, beta, 1.0, layout="BNSD")
        >>> print(len(outs), outs[0].shape)
        13 (1, 1, 64, 128)
    """
    from mindspore.msa_thirdparty._extension import load_extension

    if layout not in ("BNSD", "BSND", "NTD", "TND"):
        raise ValueError("layout must be BNSD, BSND, TND or NTD")
    packed = layout in ("TND", "NTD")
    if len(q.shape) != (3 if packed else 4):
        raise ValueError("layout rank does not match the input rank")
    if cu_seqlens is None and chunk_indices is not None:
        raise ValueError("chunk_indices requires cu_seqlens")
    if int(chunk_size) != CHUNK_SIZE:
        raise ValueError("chunk_size must be 64")
    cu = _host_ints(cu_seqlens)
    indices = _host_ints(chunk_indices)
    if cu and not indices:
        indices = _canonical_chunk_indices(cu, CHUNK_SIZE)
    mode = str(backward_mode).lower()
    if mode not in ("none", "forward", "recompute", "save"):
        raise ValueError("backward_mode must be none/forward/recompute/save")
    return load_extension().fla_npu.chunk_kda_fwd_prepare(
        q, k, v, g, beta, A_log, dt_bias, layout, float(scale), int(chunk_size),
        float(epsilon), bool(use_qk_l2norm_in_kernel), bool(use_gate_in_kernel),
        bool(use_beta_sigmoid_in_kernel), bool(allow_neg_eigval), bool(safe_gate),
        -5.0 if lower_bound is None else float(lower_bound),
        True if use_exp2 is None else bool(use_exp2),
        cu, indices, mode,
    )


npu_chunk_kda_fwd_prepare = chunk_kda_fwd_prepare

__all__ = ["chunk_kda_fwd_prepare", "npu_chunk_kda_fwd_prepare"]
