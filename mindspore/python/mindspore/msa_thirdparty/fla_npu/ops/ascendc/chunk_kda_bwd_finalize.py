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
    r"""Merge Prepare and Dhu results into KDA input and parameter gradients.

    Note:
        Ascend PyNative only; this raw backward stage has no autograd rule.
        Install one fla_npu A2/A3/A5 wheel >= 26.10.0; package metadata errors raise ImportError.
        Set ASCEND_CUSTOM_OPP_PATH before initialization; the prebuilt bridge needs aclnnChunkKdaBwdFinalize (no JIT).

    Args:
        q (Tensor): BF16 queries, shape (B, H, T, 128), or (H, T, 128) for packed inputs.
        k (Tensor): BF16 keys, same leading shape as q and last dimension 128.
        v (Tensor): BF16 values, same shape as q.
        gk (Tensor): FP32 cumulative gate, same shape as q.
        raw_g (Tensor): BF16/FP32 raw gate, same shape as q.
        beta (Tensor): BF16/FP32 decay, shape (B, H, T) or (H, T).
        a_log (Tensor): FP32 gate parameter, shape (H,).
        dt_bias (Tensor): FP32 gate bias, shape (H, 128).
        akk (Tensor): BF16 chunk intermediate, last dimension 64.
        v_new (Tensor): BF16 transformed values, same shape as q.
        h (Tensor): BF16 NT-first state, shape (B, C, H, 128, 128).
        dh (Tensor): BF16 state gradient, same shape as h.
        dv_scan (Tensor): BF16 state-scan gradient, same shape as q.
        d_aqk (Tensor): FP32 attention gradient, last dimension 64.
        dq_raw (Tensor): FP32 raw query gradient, same shape as q.

    Keyword Args:
        scale (float): Required attention scale.
        lower_bound (float): Gate lower bound in [-5, 0). Default: -5.0.
        chunk_size (int): Must be 64. Default: 64.
        safe_gate (bool): Use the safe gate form. Default: True.
        use_gate_in_kernel (bool): Compute the gate in the kernel. Default: True.
        use_exp2 (bool): Use the base-2 exponent domain. Default: True.
        state_v_first (bool): [V, K] state axes; must remain False. Default: False.
        q_rstd (Tensor, optional): FP32 statistic, paired with k_rstd. Default: None.
        k_rstd (Tensor, optional): FP32 statistic, paired with q_rstd. Default: None.
        cu_seqlens (Union[list[int], tuple[int], Tensor, None]): Increasing packed offsets. Default: None.
        chunk_indices (Union[list[int], tuple[int], Tensor, None]): Canonical pairs, derived if absent.
        use_beta_sigmoid_in_kernel (bool): Reserved on A5; must remain False there. Default: False.
        allow_neg_eigval (bool): Requires the beta-sigmoid path. Default: False.
        output_layout (str, optional): BNSD/BSND for rank 4, NTD/TND for rank 3; defaults to BNSD/NTD.

    Returns:
        tuple[Tensor], (dq, dk, dv, d_beta, d_g, d_a_log, d_dt_bias); dq/dk/dv are BF16 in output_layout.
        d_beta follows beta and drops the last dimension; d_g follows raw_g and its layout matches d_beta.
        Both retain their input dtypes; d_a_log/d_dt_bias are FP32.

    Raises:
        ValueError: If rank/layout, chunk size, gate bounds or paired optional arguments are invalid.
        RuntimeError: If the OPP is unavailable or rejects the descriptors.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> from fla_npu.ops.ascendc import chunk_kda_bwd_finalize
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> z = lambda shape, dtype=ms.bfloat16: ms.mint.zeros(shape, dtype=dtype)
        >>> q, h = z((1, 1, 64, 128)), z((1, 1, 1, 128, 128))
        >>> grads = chunk_kda_bwd_finalize(
        ...     q, q, q, z(q.shape, ms.float32), q, z((1, 1, 64)), z((1,), ms.float32),
        ...     z((1, 128), ms.float32), z((1, 1, 64, 64)), q, h, h, q,
        ...     z((1, 1, 64, 64), ms.float32), z(q.shape, ms.float32), scale=0.125)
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
