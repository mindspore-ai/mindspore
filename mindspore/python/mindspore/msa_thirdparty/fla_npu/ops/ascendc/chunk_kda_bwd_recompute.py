"""MindSpore bridge for the AscendC KDA backward recompute stage."""


def _host_ints(values):
    if values is None:
        return None
    if hasattr(values, "asnumpy"):
        values = values.asnumpy().reshape(-1).tolist()
    return [int(value) for value in values]


def chunk_kda_bwd_recompute(q, k, v, g, beta, a, chunk_size, *, A_log=None, dt_bias=None, cu_seqlens=None,
                            chunk_indices=None, use_gate_in_kernel=True, use_exp2=True, lower_bound=-5.0,
                            input_layout="BNSD"):
    r"""Recompute KDA backward saved tensors through the installed AscendC OPP.

    The operator fuses safe-gate, the in-chunk cumulative gate and the
    ``recompute_w_u_fwd`` algebra. It does not produce ``h`` or ``v_new``. In
    every 64-token chunk (with GQA expanded to ``HV`` heads):

    .. math::

        e_2 = \exp_2(gk),\quad qg = q_{hv} e_2,\quad kg = k_{hv}\exp_2(gk_{last} - gk)
        \quad w = A(k_{hv}\beta e_2),\quad u = A(v\beta)

    Install an official ``fla_npu`` release (26.10.0 or later) for your device.
    Before starting Python, set ``ASCEND_CUSTOM_OPP_PATH`` to the matching OPP.
    Its ``aclnnChunkKdaBwdRecomputeGetWorkspaceSize`` must accept ``inputLayout``.
    The first call loads the prebuilt MindSpore bridge without JIT compilation.

    Args:
        q (Tensor): BF16 query, shape ``(B, HK, T, 128)`` in BNSD.
        k (Tensor): BF16 key, same shape as ``q``.
        v (Tensor): BF16 value, shape ``(B, HV, T, 128)``.
        g (Tensor): BF16 or FP32 raw gate, shape ``(B, HV, T, 128)``.
        beta (Tensor): BF16 or FP32 delta coefficient, shape ``(B, HV, T)``.
        a (Tensor): BF16 saved triangular solution, shape ``(B, HV, T, 64)``.
        chunk_size (int): Chunk size; the upstream operator supports 64.

    Keyword Args:
        A_log (Tensor, optional): FP32 gate parameter, shape ``(HV,)``; needed when
            ``use_gate_in_kernel=True``. Default: ``None``.
        dt_bias (Tensor, optional): FP32 gate bias, shape ``(HV, 128)`` or an
            equivalent flat view. Default: ``None``.
        cu_seqlens (Union[list[int], tuple[int], Tensor, None], optional): Host
            sequence boundaries for packed inputs. Default: ``None``.
        chunk_indices (Union[list[int], tuple[int], Tensor, None], optional):
            Host canonical sequence-major ``(seq_id, local_chunk_id)`` pairs.
            Default: ``None``.
        use_gate_in_kernel (bool): Compute safe gate in the kernel and return
            ``gk``. When false, ``gk`` is ``None``. Default: ``True``.
        use_exp2 (bool): Accumulate the gate in log2 domain. Default: ``True``.
        lower_bound (float): Safe-gate lower bound in ``[-5.0, 0.0)``.
            Default: ``-5.0``.
        input_layout (str): Only ``"BNSD"`` and ``"NTD"`` are accepted; the
            attribute does not silently transpose the tensors. Default:
            ``"BNSD"``.

    Returns:
        tuple: ``(gk, w, u, qg, kg)``. ``w`` and ``u`` follow ``v``'s shape and
        dtype; ``qg`` and ``kg`` follow ``g``'s shape and are BF16; ``gk`` is
        FP32 with ``g``'s shape and is ``None`` when ``use_gate_in_kernel`` is
        false. The upstream ACLNN output order is ``w, u, qg, kg, gk``; this
        public Python entry reorders it to start with ``gk``.

    Raises:
        ValueError: If ``input_layout`` is not ``"BNSD"`` or ``"NTD"``.
        RuntimeError: If ``chunk_size`` differs from 64, ``A_log`` is missing with
            ``use_gate_in_kernel=True``, or the installed OPP lacks the ACLNN
            symbol or rejects the input descriptors.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> from fla_npu.ops.ascendc import chunk_kda_bwd_recompute
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> z = lambda shape, dtype=ms.bfloat16: ms.mint.zeros(shape, dtype=dtype)
        >>> q = z((1, 1, 64, 128))
        >>> g, beta, a = z(q.shape), z((1, 1, 64)), z((1, 1, 64, 64))
        >>> gk, w, u, qg, kg = chunk_kda_bwd_recompute(
        ...     q, q, q, g, beta, a, 64, A_log=z((1,), ms.float32))
        >>> gk.shape, w.shape, u.shape, qg.shape, kg.shape
        ((1, 1, 64, 128), (1, 1, 64, 128), (1, 1, 64, 128), (1, 1, 64, 128), (1, 1, 64, 128))
    """
    if input_layout not in ("BNSD", "NTD"):
        raise ValueError("Recompute input_layout must be BNSD or NTD")
    if chunk_size != 64:
        raise RuntimeError("npu_chunk_kda_bwd_recompute: chunk_size must be 64.")
    if use_gate_in_kernel and A_log is None:
        raise RuntimeError("npu_chunk_kda_bwd_recompute: A_log is required when use_gate_in_kernel=True.")
    if use_exp2 is None:
        use_exp2 = True
    if lower_bound is None:
        lower_bound = -5.0
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().fla_npu.chunk_kda_bwd_recompute(
        q, k, v, g, beta, a, A_log, dt_bias, _host_ints(cu_seqlens), _host_ints(chunk_indices),
        int(chunk_size), bool(use_exp2), float(lower_bound), str(input_layout), bool(use_gate_in_kernel)
    )


npu_chunk_kda_bwd_recompute = chunk_kda_bwd_recompute

__all__ = ["chunk_kda_bwd_recompute", "npu_chunk_kda_bwd_recompute"]
