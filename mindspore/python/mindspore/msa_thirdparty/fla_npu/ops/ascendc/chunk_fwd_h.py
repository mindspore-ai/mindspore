"""MindSpore bridge for the AscendC chunk-local forward states operator."""


def _host_ints(values):
    if values is None:
        return None
    if hasattr(values, "asnumpy"):
        values = values.asnumpy().reshape(-1).tolist()
    return [int(value) for value in values]


def _canonical_chunk_indices(cu_seqlens, chunk_size):
    """Derive the canonical sequence-major (sequence, chunk) pairs."""
    indices = []
    for sequence, (begin, end) in enumerate(zip(cu_seqlens, cu_seqlens[1:])):
        for chunk in range((end - begin + chunk_size - 1) // chunk_size):
            indices.extend((sequence, chunk))
    return indices


def chunk_fwd_h(k, w, u, *, g=None, gk=None, initial_state=None, output_final_state=False, chunk_size=64,
                save_new_value=True, cu_seqlens=None, chunk_indices=None, use_exp2=False, state_v_first=False):
    r"""Compute chunk-local states ``h`` and the recomputed ``v`` for GDN/KDA.

    For each chunk the operator writes the incoming state ``h`` before updating
    it, and ``v_new = u - w H``. The state update uses exactly one of the
    scalar gate ``g`` or the key-wise gate ``gk``.

    Note:
        Only Ascend PyNative execution is supported. This raw forward stage has
        no autograd rule; the GDN/KDA backward stages are separate public
        APIs. A compatible upstream fla_npu OPP must be on
        ``ASCEND_CUSTOM_OPP_PATH`` before MindSpore initializes. The shared
        C++ bridge is prebuilt with MindSpore and loaded on first use.

    Args:
        k (Tensor): BF16 keys, shape :math:`(B, HK, T, 128)`. In ``gk`` mode
            ``k`` is the prepared ``kg`` and its head count equals HV.
        w (Tensor): BF16 keys for the value path, shape :math:`(B, HV, T, 128)`.
        u (Tensor): BF16 values, shape :math:`(B, HV, T, 128)`.

    Keyword Args:
        g (Tensor, optional): BF16 or FP32 scalar gate, shape
            :math:`(B, HV, T)`. Requires ``HV >= HK`` and ``HV % HK == 0``.
            Provide exactly one of ``g`` and ``gk``. Default: ``None``.
        gk (Tensor, optional): BF16 or FP32 key-wise gate, shape
            :math:`(B, HV, T, 128)`. Requires ``HK == HV``. Default: ``None``.
        initial_state (Tensor, optional): BF16 or FP32 state, shape
            :math:`(N, HV, K, V)`, or :math:`(N, HV, V, K)` when
            ``state_v_first`` is True. Default: ``None``.
        output_final_state (bool, optional): Also return the final state.
            Default: ``False``.
        chunk_size (int, optional): Must be 64. Default: ``64``.
        save_new_value (bool, optional): Reserved; must stay True.
            Default: ``True``.
        cu_seqlens (Union[list[int], tuple[int], Tensor, None], optional):
            Strictly increasing sequence offsets from 0 to T. Variable-length
            inputs require B = 1. Default: ``None``.
        chunk_indices (Union[list[int], tuple[int], Tensor, None], optional):
            Flattened canonical (sequence_id, local_chunk_id) pairs, derived
            from ``cu_seqlens`` when omitted. Default: ``None``.
        use_exp2 (bool, optional): Use ``exp2`` instead of ``exp`` in the gate.
            Default: ``False``.
        state_v_first (bool, optional): Interpret the last two state axes as
            ``[V, K]`` instead of ``[K, V]``. Default: ``False``.

    Returns:
        tuple: ``(h, v_new, final_state)``. ``h`` is BF16 with shape
        :math:`(B, C, HV, K, V)` (``V, K`` when ``state_v_first`` is True),
        ``v_new`` is BF16 with shape :math:`(B, HV, T, V)`, and ``final_state``
        follows the same state axes as ``h`` and is returned only when
        ``output_final_state`` is True (``None`` otherwise).

    Raises:
        RuntimeError: If ``g`` and ``gk`` are not exclusive, an input dtype or
            shape violates the contract, ``chunk_size`` is not 64, or the OPP
            is unavailable or rejects the descriptors.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import numpy as np
        >>> import mindspore as ms
        >>> from fla_npu.ops.ascendc import chunk_fwd_h
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> k = ms.Tensor(np.zeros((1, 1, 64, 128), np.float32) * 0.05, ms.bfloat16)
        >>> w = ms.Tensor(np.zeros((1, 1, 64, 128), np.float32) * 0.05, ms.bfloat16)
        >>> u = ms.Tensor(np.zeros((1, 1, 64, 128), np.float32) * 0.05, ms.bfloat16)
        >>> g = ms.Tensor(np.zeros((1, 1, 64), np.float32) - 0.5, ms.float32)
        >>> h, v_new, final_state = chunk_fwd_h(k, w, u, g=g)
        >>> print(h.shape, v_new.shape, final_state)
        (1, 1, 1, 128, 128) (1, 1, 64, 128) None
    """
    from mindspore.msa_thirdparty._extension import load_extension

    chunk_size = int(chunk_size)
    cu_seqlens = _host_ints(cu_seqlens)
    chunk_indices = _host_ints(chunk_indices)
    if cu_seqlens and not chunk_indices:
        chunk_indices = _canonical_chunk_indices(cu_seqlens, chunk_size)
    outputs = load_extension().fla_npu.chunk_fwd_h(
        k, w, u, g, gk, initial_state, bool(output_final_state), chunk_size, bool(save_new_value),
        cu_seqlens, chunk_indices, bool(use_exp2), bool(state_v_first))
    if not output_final_state:
        return outputs[0], outputs[1], None
    return outputs[0], outputs[1], outputs[2]


npu_chunk_fwd_h = chunk_fwd_h

__all__ = ["chunk_fwd_h", "npu_chunk_fwd_h"]
