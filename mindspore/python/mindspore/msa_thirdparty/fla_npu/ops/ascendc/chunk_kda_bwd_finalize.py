"""MindSpore bridge for the AscendC KDA backward finalize stage."""


def _host_ints(values):
    if values is None:
        return None
    if hasattr(values, "asnumpy"):
        values = values.asnumpy().reshape(-1).tolist()
    return [int(value) for value in values]


def _canonical_chunk_indices(cu_seqlens, chunk_size):
    indices = []
    for sequence in range(len(cu_seqlens) - 1):
        length = cu_seqlens[sequence + 1] - cu_seqlens[sequence]
        for local in range((length + chunk_size - 1) // chunk_size):
            indices.extend((sequence, local))
    return indices


def chunk_kda_bwd_finalize(q, k, v, gk, raw_g, beta, a_log, dt_bias, akk, v_new, h, dh, dv_scan, d_aqk,
                           dq_raw, *, scale, lower_bound=-5.0, chunk_size=64, safe_gate=True,
                           use_gate_in_kernel=True, use_exp2=True, state_v_first=False, q_rstd=None,
                           k_rstd=None, cu_seqlens=None, chunk_indices=None,
                           use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False, output_layout=None):
    r"""Finalize KDA gradients using the installed AscendC OPP.

    The stage merges the Prepare and Dhu results into the Q/K/V, beta and gate
    gradients plus the ``a_log``/``dt_bias`` parameter gradients.

    Note:
        Only Ascend PyNative execution is supported. This raw backward stage
        has no autograd rule of its own: the returned ``d_a_log``/``d_dt_bias``
        are ordinary tensors.
        A compatible upstream fla_npu OPP exporting ``aclnnChunkKdaBwdFinalize``
        must be on ``ASCEND_CUSTOM_OPP_PATH`` before MindSpore initializes. The
        shared C++ bridge is prebuilt with MindSpore and loaded on first use.
        ``raw_g`` and ``beta`` accept BF16 or FP32 and their gradients follow the
        matching input dtype; ``a_log``/``dt_bias`` and their gradients are FP32.
        On A5, ``use_beta_sigmoid_in_kernel`` is reserved and must stay ``False``.
        Installing the upstream wheel is required: importing the ``fla_npu``
        adapter checks the installed distribution metadata and accepts exactly
        one of the A2/A3/A5 wheels at version ``>= 26.10.0``; a missing, invalid,
        too-old, or multi-chip installation raises ``ImportError``. The numeric
        floor follows the fixed upstream source line and does not prove commit
        ancestry or ABI compatibility. The upstream wheel's start-up hook
        normally sets ``ASCEND_CUSTOM_OPP_PATH``; the adapter neither locates
        nor rewrites the OPP binary. Ascend MindSpore builds compile all
        third-party C++ bridges into the single ``mindspore.msa_thirdparty._ms_ops``
        extension, and this operator registers under its ``fla_npu`` submodule;
        the first call only imports that module and never triggers a compile.
        Numerical acceptance compares real ``torch_npu`` with MSAdapter on the
        same inputs. The pinned upstream ``tests/atk/chunk_kda_bwd_finalize`` is
        a Phase-A asset whose CPU reference returns all zeros, so it describes
        only the ABI order, shapes and dtypes and is not a numerical golden.

    Args:
        q (Tensor): BF16 queries, shape :math:`(B, H, T, 128)` or
            :math:`(H, T, 128)` for packed inputs.
        k (Tensor): BF16 keys, same leading shape as ``q`` and last dim 128.
        v (Tensor): BF16 values, same shape as ``q``.
        gk (Tensor): FP32 cumulative gate, same shape as ``q``.
        raw_g (Tensor): BF16 or FP32 raw gate, same shape as ``q``.
        beta (Tensor): BF16 or FP32 decay parameter, shape :math:`(B, H, T)`
            or :math:`(H, T)`.
        a_log (Tensor): FP32 gate parameter, shape :math:`(H,)`.
        dt_bias (Tensor): FP32 gate bias, shape :math:`(H, 128)`.
        akk (Tensor): BF16 chunk-intermediate term, last dimension 64.
        v_new (Tensor): BF16 transformed values, same shape as ``q``.
        h (Tensor): BF16 forward state, NT-first :math:`(B, C, H, 128, 128)`.
        dh (Tensor): BF16 state gradient, same shape as ``h``.
        dv_scan (Tensor): BF16 state-scan gradient, same shape as ``q``.
        d_aqk (Tensor): FP32 chunk attention gradient, last dimension 64.
        dq_raw (Tensor): FP32 raw query gradient, same shape as ``q``.

    Keyword Args:
        scale (float): Attention scale. Required.
        lower_bound (float, optional): Gate lower bound in :math:`[-5, 0)`.
            Default: ``-5.0``.
        chunk_size (int, optional): Chunk size; must be 64. Default: ``64``.
        safe_gate (bool, optional): Use the safe gate form. Default: ``True``.
        use_gate_in_kernel (bool, optional): Compute the gate in the kernel.
            Default: ``True``.
        use_exp2 (bool, optional): Use exp2 gate math. Default: ``True``.
        state_v_first (bool, optional): Whether the last two state axes are
            ``[V, K]``. Must be ``False``. Default: ``False``.
        q_rstd (Tensor, optional): FP32 normalization statistic; must be given
            together with ``k_rstd``. Default: ``None``.
        k_rstd (Tensor, optional): FP32 normalization statistic; must be given
            together with ``q_rstd``. Default: ``None``.
        cu_seqlens (Union[list[int], tuple[int], Tensor, None], optional):
            Strictly increasing sequence offsets for packed sequences. Default:
            ``None``.
        chunk_indices (Union[list[int], tuple[int], Tensor, None], optional):
            Canonical (sequence, local chunk) pairs; derived from ``cu_seqlens``
            when omitted. Default: ``None``.
        use_beta_sigmoid_in_kernel (bool, optional): Reserved on A5 and must
            stay ``False``. Default: ``False``.
        allow_neg_eigval (bool, optional): Requires the beta-sigmoid path.
            Default: ``False``.
        output_layout (str, optional): ``"BNSD"``/``"BSND"`` for batched inputs,
            ``"NTD"``/``"TND"`` for packed inputs. Defaults to ``"BNSD"``
            (rank 4) or ``"NTD"`` (rank 3).

    Returns:
        tuple[Tensor], seven gradients in the order ``(dq, dk, dv, d_beta, d_g,
        d_a_log, d_dt_bias)``. ``dq``/``dk``/``dv`` are BF16 laid out by
        ``output_layout``; ``d_beta`` follows ``beta`` and drops the last
        dimension; ``d_g`` follows ``raw_g`` and is laid out with ``d_beta``;
        ``d_a_log``/``d_dt_bias`` are FP32.

    Raises:
        ValueError: If ``output_layout`` does not match the input rank, a
            required precondition fails (``allow_neg_eigval`` without the
            beta-sigmoid path, ``chunk_indices`` without ``cu_seqlens`` or only
            one of ``q_rstd``/``k_rstd``), ``chunk_size`` is not 64,
            ``lower_bound`` is outside :math:`[-5, 0)`, or ``q`` is not rank 3
            or 4.
        RuntimeError: If the OPP is unavailable or rejects the input
            descriptors.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import numpy as np
        >>> import mindspore as ms
        >>> from fla_npu.ops.ascendc import chunk_kda_bwd_finalize
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> def bf16(shape):
        ...     return ms.Tensor(np.zeros(shape, np.float32), ms.bfloat16)
        >>> q, k, v = bf16((1, 1, 64, 128)), bf16((1, 1, 64, 128)), bf16((1, 1, 64, 128))
        >>> h = bf16((1, 1, 1, 128, 128))
        >>> grads = chunk_kda_bwd_finalize(
        ...     q, k, v, ms.Tensor(np.zeros((1, 1, 64, 128), np.float32)), bf16((1, 1, 64, 128)),
        ...     bf16((1, 1, 64)), ms.Tensor(np.zeros((1,), np.float32)),
        ...     ms.Tensor(np.zeros((1, 128), np.float32)), bf16((1, 1, 64, 64)), v, h, h, v,
        ...     ms.Tensor(np.zeros((1, 1, 64, 64), np.float32)),
        ...     ms.Tensor(np.zeros((1, 1, 64, 128), np.float32)),
        ...     scale=0.125)
        >>> len(grads)
        7
    """
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("chunk_kda_bwd_finalize: allow_neg_eigval=True requires use_beta_sigmoid_in_kernel=True.")
    if q.ndim not in (3, 4):
        raise ValueError("q must have rank 3 or 4")
    rank3 = q.ndim == 3
    if output_layout is None:
        output_layout = "NTD" if rank3 else "BNSD"
    valid_layouts = ("NTD", "TND") if rank3 else ("BNSD", "BSND")
    if output_layout not in valid_layouts:
        raise ValueError("output_layout does not match input rank")
    if cu_seqlens is None and chunk_indices is not None:
        raise ValueError("chunk_indices requires cu_seqlens")
    if (q_rstd is None) != (k_rstd is None):
        raise ValueError("q_rstd and k_rstd must appear together")
    if chunk_size != 64:
        raise ValueError("chunk_size must be 64")
    if not -5.0 <= float(lower_bound) < 0.0:
        raise ValueError("lower_bound must be in [-5.0, 0.0)")
    cu_seqlens = _host_ints(cu_seqlens)
    chunk_indices = _host_ints(chunk_indices)
    if cu_seqlens and not chunk_indices:
        chunk_indices = _canonical_chunk_indices(cu_seqlens, 64)
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().fla_npu.chunk_kda_bwd_finalize(
        q, k, v, gk, raw_g, beta, a_log, dt_bias, akk, v_new, h, dh, dv_scan, d_aqk, dq_raw, q_rstd, k_rstd,
        output_layout, float(scale), float(lower_bound), int(chunk_size), bool(safe_gate),
        bool(use_gate_in_kernel), bool(use_exp2), bool(state_v_first), bool(use_beta_sigmoid_in_kernel),
        bool(allow_neg_eigval), cu_seqlens, chunk_indices
    )


npu_chunk_kda_bwd_finalize = chunk_kda_bwd_finalize

__all__ = ["chunk_kda_bwd_finalize", "npu_chunk_kda_bwd_finalize"]
