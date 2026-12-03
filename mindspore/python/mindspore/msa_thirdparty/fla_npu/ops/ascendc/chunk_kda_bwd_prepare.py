"""MindSpore bridge for the AscendC KDA backward prepare stage."""

import math


def _host_ints(values):
    if values is None:
        return None
    if hasattr(values, "asnumpy"):
        values = values.asnumpy().reshape(-1).tolist()
    return list(values)


def chunk_kda_bwd_prepare(aqk, v_new, d_o, h, *, scale, layout, chunk_size=64, state_v_first=False,
                          cu_seqlens=None, chunk_indices=None):
    r"""Compute the first KDA backward stage from the installed AscendC OPP.

    For every 64-token chunk this stage produces the partial gradients

    .. math::

        d_{aqk} = \mathrm{tril}(d_o \, v_{new}^{T}) \cdot scale,\quad
        dv = a_{qk}^{T} d_o,\quad
        dq_{raw} = d_o \, h^{T} .

    ``d_aqk`` and ``dq_raw`` are FP32 and ``dv`` is BF16; all three outputs are
    contiguous head-major. The key and value dimensions are fixed at 64 and 128,
    and the chunk size is 64. ``state_v_first=True`` reads ``d_o @ h`` instead of
    ``d_o @ h.T``.

    Note:
        Only Ascend PyNative execution is supported. This stage is a raw forward
        compute of the backward chain and has no autograd rule of its own.
        A compatible upstream fla_npu OPP must be on ``ASCEND_CUSTOM_OPP_PATH``
        before MindSpore initializes. The shared C++ bridge is prebuilt with
        MindSpore and loaded on first use.

    Args:
        aqk (Tensor): BF16 contiguous chunk attention, shape
            :math:`(B, H, T, 64)` / :math:`(B, T, H, 64)` for rank 4 and
            :math:`(H, T, 64)` / :math:`(T, H, 64)` for packed inputs.
        v_new (Tensor): BF16 contiguous values with the same leading axes as
            ``aqk`` and last dimension 128.
        d_o (Tensor): BF16 contiguous output gradient with the same leading axes
            as ``aqk`` and last dimension 128.
        h (Tensor): BF16 chunk-major states, shape
            :math:`(B, C, H, 128, 128)` or :math:`(C, H, 128, 128)` for packed
            inputs. ``C`` is ``ceil(T/64)`` per batch, or the sum of
            ``ceil(seq_len/64)`` across packed sequences.

    Keyword Args:
        scale (float): Finite scaling factor applied to ``d_aqk``.
        layout (str): ``"BNSD"``, ``"BSND"``, ``"NTD"`` or ``"TND"``. The layout
            selects the rank and axis order; ``cu_seqlens`` decides whether the
            call is variable-length.
        chunk_size (int, optional): Chunk size, fixed at 64. Default: ``64``.
        state_v_first (bool, optional): Whether the last two state axes are
            [V, K] instead of [K, V]. Default: ``False``.
        cu_seqlens (Union[list[int], tuple[int], Tensor, None], optional):
            Sequence offsets starting at 0 and ending at T. Variable-length
            inputs require B = 1. Default: ``None``.
        chunk_indices (Union[list[int], tuple[int], Tensor, None], optional):
            Flattened canonical (sequence_id, local_chunk_id) pairs. Derived from
            ``cu_seqlens`` by the operator when omitted; it cannot be passed
            without ``cu_seqlens``. Default: ``None``.

    Returns:
        tuple[Tensor], the head-major ``(d_aqk, dv, dq_raw)`` triple with shapes
        :math:`(..., T, 64)`, :math:`(..., T, 128)` and :math:`(..., T, 128)`.

    Raises:
        RuntimeError: If ``layout`` does not match the input rank, ``chunk_size`` is
            not 64, ``scale`` is not finite, ``chunk_indices`` is given without
            ``cu_seqlens``, the metadata is not canonical, or the OPP is unavailable
            or rejects the descriptors.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import numpy as np
        >>> import mindspore as ms
        >>> from fla_npu.ops.ascendc import chunk_kda_bwd_prepare
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> a = ms.Tensor(np.zeros((1, 1, 64, 64), np.float32), ms.bfloat16)
        >>> v = ms.Tensor(np.zeros((1, 1, 64, 128), np.float32), ms.bfloat16)
        >>> h = ms.Tensor(np.zeros((1, 1, 1, 128, 128), np.float32), ms.bfloat16)
        >>> d_aqk, dv, dq_raw = chunk_kda_bwd_prepare(a, v, v, h, scale=0.125, layout="BNSD")
        >>> print(d_aqk.shape, dv.shape, dq_raw.shape)
        (1, 1, 64, 64) (1, 1, 64, 128) (1, 1, 64, 128)
    """
    from mindspore.msa_thirdparty._extension import load_extension

    # The pinned upstream entry rejects these on the host before dispatching and
    # never queues device work, so a documented rejection is observable at the
    # call site as a RuntimeError. The C++ bridge runs the same checks inside the
    # PyNative launch task, where an exception only surfaces asynchronously;
    # validating here keeps the Python contract synchronous and identical in type
    # to the pinned upstream entry (verified for both its stable and ctypes
    # backends).
    packed = layout in ("NTD", "TND")
    if not packed and layout != "BNSD" and layout != "BSND":
        raise RuntimeError("chunk_kda_bwd_prepare: layout must be BNSD, BSND, NTD or TND.")
    if len(aqk.shape) != (3 if packed else 4):
        raise RuntimeError("chunk_kda_bwd_prepare: aqk rank does not match layout.")
    if int(chunk_size) != 64:
        raise RuntimeError(f"chunk_kda_bwd_prepare: chunk_size must be 64, got {int(chunk_size)}.")
    if not math.isfinite(float(scale)):
        raise RuntimeError(f"chunk_kda_bwd_prepare: scale must be finite, got {float(scale)}.")
    if cu_seqlens is None and chunk_indices is not None:
        raise RuntimeError("chunk_kda_bwd_prepare: chunk_indices requires cu_seqlens.")
    cu_seqlens = _host_ints(cu_seqlens)
    chunk_indices = _host_ints(chunk_indices)
    return load_extension().fla_npu.chunk_kda_bwd_prepare(
        aqk, v_new, d_o, h, layout, float(scale), int(chunk_size), bool(state_v_first), cu_seqlens, chunk_indices
    )


npu_chunk_kda_bwd_prepare = chunk_kda_bwd_prepare

__all__ = ["chunk_kda_bwd_prepare", "npu_chunk_kda_bwd_prepare"]
