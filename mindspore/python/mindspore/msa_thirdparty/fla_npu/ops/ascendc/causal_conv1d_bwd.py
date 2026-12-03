"""MindSpore bridge for the AscendC causal convolution backward stage."""

_LAYOUTS = ("BSND", "BSH", "BNSD", "TND", "NTD")
_ACTIVATIONS = (0, 1, 2)


def _host_ints(values):
    """Accept Python sequences and host Tensors for the query_start_loc array."""
    if values is None:
        return None
    if hasattr(values, "asnumpy"):
        values = values.asnumpy().reshape(-1).tolist()
    return [int(value) for value in values]


def _check_layout(input_layout):
    """Match the upstream wrapper: the layout name is mapped through its table."""
    name = "BSND" if input_layout is None else str(input_layout)
    if name not in _LAYOUTS:
        raise RuntimeError(
            f"npu_causal_conv1d_bwd: input_layout must be one of {sorted(_LAYOUTS)}, "
            f"got {input_layout!r}")
    return name


def causal_conv1d_bwd(x, y, weight, dy, initial_state=None, dht=None, *,
                      query_start_loc=None, activation=0,
                      input_layout="BSND"):
    r"""Gradients of the causal Conv1d: :math:`dx`, :math:`dweight`, :math:`db`, :math:`d(initial\_state)`.

    Note:
        Only Ascend PyNative execution is supported. This is the raw backward
        compute stage; upstream binds it from ``causal_conv1d``'s autograd rule,
        so callers supply the pre-activation output ``y`` and the upstream
        gradient ``dy`` themselves.

        ``input_layout`` only describes how ``y`` and ``dy`` are physically laid
        out; ``x`` and the returned ``dx`` always use the logical layout. It also
        selects whether the returned state gradient carries one row per batch
        entry (fixed layouts) or one per segment (``TND``/``NTD``).

        A compatible upstream fla_npu OPP must be on ``ASCEND_CUSTOM_OPP_PATH``
        before MindSpore initializes. The shared C++ bridge is prebuilt with
        MindSpore and loaded on first use.

    Args:
        x (Tensor): Logical input, FP16/BF16/FP32, shape :math:`(B, T, D)` for a
            fixed batch or :math:`(totalTokens, D)` for packed sequences.
        y (Union[Tensor, None]): Forward pre-activation output, physical layout
            given by ``input_layout``. May be ``None`` only when
            ``activation`` is 0.
        weight (Tensor): Convolution weight of the same dtype as ``x``, shape
            :math:`(W, D)`.
        dy (Tensor): Output gradient of ``x``'s dtype, laid out like ``y``.
        initial_state (Union[Tensor, None], optional): Initial convolution state,
            logical shape :math:`(B, W, D)`. Default: ``None``.
        dht (Union[Tensor, None], optional): Final convolution-state gradient,
            logical shape :math:`(B, W, D)`. Default: ``None``.

    Keyword Args:
        query_start_loc (Union[list[int], tuple[int], Tensor, None], optional):
            Host sequence offsets of length ``B + 1`` starting at 0 and ending at
            ``totalTokens``. Required for ``TND``/``NTD``. Default: ``None``.
        activation (int, optional): ``0`` for no activation, ``1`` for SiLU and
            ``2`` for Swish (equivalent to SiLU). ``1``/``2`` require ``y``.
            Default: ``0``.
        input_layout (str, optional): ``"BSND"``/``"BSH"`` for a fixed batch and
            logical ``y``/``dy``, ``"BNSD"`` for a fixed batch with a
            :math:`(B, N, T, D/N)` ``y``/``dy``, ``"TND"``/``"NTD"`` for packed
            sequences with logical or :math:`(N, totalTokens, D/N)` ``y``/``dy``.
            Default: ``"BSND"``.

    Returns:
        tuple[Tensor], ``(dx, dw, db, dh0)``. ``dx`` follows ``x``'s logical
        shape and ``x``'s dtype, ``dw`` has shape :math:`(W, D)` and ``db``
        shape :math:`(D,)`, both in the input dtype, and ``dh0`` has logical
        shape :math:`(B, W, D)` in ``x``'s dtype. ``dh0``'s first dimension is
        the batch size for fixed layouts or the number of segments for
        ``TND``/``NTD``.

    Note:
        ``dh0`` is only defined when ``initial_state`` is supplied. The vendor
        operator writes ``dh0`` only for a non-null ``initialStateOptional``
        (its kernel guard is ``dh0 != nullptr && useInitialState``); without
        ``initial_state`` that output carries no computed value. The tuple still
        returns four entries per the public signature, but callers must not
        inspect ``dh0`` in that case. The fixed upstream ATK acceptance likewise
        compares only ``dx``, ``dw`` and ``db``.

    Raises:
        RuntimeError: If ``activation`` is not 0/1/2, ``y`` is missing for an
            enabled activation, ``TND``/``NTD`` lacks ``query_start_loc``, or the
            OPP is unavailable and rejects the descriptors.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import numpy as np
        >>> import mindspore as ms
        >>> from fla_npu.ops.ascendc import causal_conv1d_bwd
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> x = ms.Tensor(np.zeros((1, 8, 16), np.float32), ms.bfloat16)
        >>> w = ms.Tensor(np.zeros((4, 16), np.float32), ms.bfloat16)
        >>> dy = ms.Tensor(np.zeros((1, 8, 16), np.float32), ms.bfloat16)
        >>> dx, dw, db, dh0 = causal_conv1d_bwd(x, None, w, dy)
        >>> print(dx.shape, dw.shape, db.shape, dh0.shape)
        (1, 8, 16) (4, 16) (16,) (1, 4, 16)
    """
    activation = int(activation)
    if activation not in _ACTIVATIONS:
        raise RuntimeError(f"npu_causal_conv1d_bwd: activation must be 0, 1 or 2, got {activation}")
    if activation != 0 and y is None:
        raise RuntimeError("npu_causal_conv1d_bwd: y is required when activation is 1 or 2")
    layout = _check_layout(input_layout)
    qsl = _host_ints(query_start_loc)
    if layout in ("TND", "NTD") and not qsl:
        raise RuntimeError("npu_causal_conv1d_bwd: query_start_loc is required for TND/NTD")
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().fla_npu.causal_conv1d_bwd(
        x, y, weight, dy, initial_state, dht, activation, layout, qsl
    )


npu_causal_conv1d_bwd = causal_conv1d_bwd

__all__ = ["causal_conv1d_bwd", "npu_causal_conv1d_bwd"]
