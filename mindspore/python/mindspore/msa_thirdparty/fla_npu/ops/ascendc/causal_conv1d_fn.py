"""MindSpore bridge for the AscendC causal convolution prefill stage."""

_PAD_SLOT_ID = -1
_NULL_BLOCK_ID = 0
# The operator takes the activation as a C string, not as a numeric enum.
_DISABLED_NULL_BLOCK_ID = -1
_CONV1D_ACTIVATIONS = {"none", "silu", "swish"}


def _activation_name(activation):
    """Match the upstream wrapper: None means ``none``, a bad name is refused."""
    name = "none" if activation is None else str(activation)
    if name not in _CONV1D_ACTIVATIONS:
        raise ValueError(
            f"activation must be None, 'silu', or 'swish', got {activation!r}")
    return name


def _host_ints(values):
    """Accept Python sequences and Tensors for the host metadata twins."""
    if values is None:
        return None
    if hasattr(values, "asnumpy"):
        values = values.asnumpy().reshape(-1).tolist()
    return [int(value) for value in values]


def _reject_scheduling(**values):
    """The Ascend operator implements neither block cache nor APC scheduling."""
    enabled = [name for name, value in values.items() if value is not None]
    if enabled:
        raise NotImplementedError(
            "CausalConv1d APC/block-cache scheduling is not supported by the "
            "Ascend operator: " + ", ".join(enabled))


def _check_weight_and_state(weight, conv_states):
    """Validate the weight shape and the optional state rows; return the dim.

    Mirrors the upstream wrapper, which rejects these before the operator runs.
    """
    if weight.dim() != 2:
        raise ValueError(f"weight must have shape (width, dim), got {tuple(weight.shape)}")
    width, dim = int(weight.shape[0]), int(weight.shape[1])
    if width not in (2, 3, 4):
        raise ValueError(f"weight width must be one of [2, 3, 4], got {width}")
    if dim % 16 != 0:
        raise ValueError(f"weight dim must be divisible by 16, got {dim}")
    if conv_states is None or conv_states.numel() == 0:
        return dim
    if conv_states.dim() != 3:
        raise ValueError(
            "conv_state(s) must have shape (num_cache_lines, state_len, dim), "
            f"got {tuple(conv_states.shape)}")
    if int(conv_states.shape[2]) != dim:
        raise ValueError(
            f"conv_state(s) dim {int(conv_states.shape[2])} must match weight dim {dim}")
    if int(conv_states.shape[1]) < width - 1:
        raise ValueError(
            f"conv_state(s) state_len must be at least width - 1 ({width - 1}), "
            f"got {int(conv_states.shape[1])}")
    return dim


def _check_data_tensors(x, weight, bias, conv_states):
    """The data tensors carry x's dtype and live on x's device, as upstream requires."""
    if weight.dtype != x.dtype:
        raise TypeError(f"weight dtype {weight.dtype} must match x dtype {x.dtype}")
    if bias is not None and bias.dtype != x.dtype:
        raise TypeError(f"bias dtype {bias.dtype} must match x dtype {x.dtype}")
    if conv_states is not None and conv_states.dtype != x.dtype:
        raise TypeError(f"conv_state(s) dtype {conv_states.dtype} must match x dtype {x.dtype}")


def causal_conv1d_fn(x, weight, bias, conv_states=None,
                     query_start_loc=None, cache_indices=None,
                     has_initial_state=None, activation="silu",
                     pad_slot_id=_PAD_SLOT_ID,
                     null_block_id=_NULL_BLOCK_ID,
                     block_idx_first_scheduled_token=None,
                     block_idx_last_scheduled_token=None,
                     initial_state_idx=None, num_computed_tokens=None,
                     block_size_to_align=0, metadata=None,
                     validate_data=False, *, query_start_loc_cpu=None,
                     cache_indices_cpu=None, has_initial_state_cpu=None,
                     head_num=0):
    r"""Convolve ``x`` and roll its tail into ``conv_states`` (FN/prefill).

    Note:
        Only Ascend PyNative execution is supported. This raw forward stage
        has no autograd rule; upstream binds backward through the separate
        ``causal_conv1d_bwd`` operator. ``conv_states`` is written in place
        and must not require gradients.

        A compatible upstream fla_npu OPP must be on ``ASCEND_CUSTOM_OPP_PATH``
        before MindSpore initializes. The shared C++ bridge is prebuilt with
        MindSpore and loaded on first use.

    Args:
        x (Tensor): Dim-last FP16/BF16 input, shape :math:`(T, D)` for packed
            sequences or :math:`(B, S, D)` for a fixed batch.
        weight (Tensor): FP16/BF16 convolution weight, shape :math:`(W, D)`,
            where ``W`` is 2, 3 or 4 and ``D`` is a multiple of 16.
        bias (Union[Tensor, None]): Optional FP16/BF16 bias, shape :math:`(D,)`.
        conv_states (Union[Tensor, None], optional): FP16/BF16 state rows,
            shape :math:`(N, L, D)` with ``L >= W - 1``. Omitted state starts
            from zero history. Default: ``None``.

    Keyword Args:
        query_start_loc (Union[Tensor, None], optional): INT32 device sequence
            offsets of length ``B + 1``, required for a 2-D ``x``.
            Default: ``None``.
        cache_indices (Union[Tensor, None], optional): INT32 device state-row
            indices of length ``B``. Default: ``None``.
        has_initial_state (Union[Tensor, None], optional): BOOL/INT32 device
            flag of length ``B`` selecting which rows start from history.
            Default: ``None``.
        activation (Union[str, None], optional): ``"silu"``, ``"swish"`` or
            ``"none"``, where ``None`` also means no activation.
            Default: ``"silu"``.
        pad_slot_id (int, optional): Padding row skipped by FN.
            Default: ``-1``.
        null_block_id (Union[int, None], optional): Reserved null-block rows
            skipped when non-negative; ``None`` disables the filter.
            Default: ``0``.
        block_idx_first_scheduled_token (Union[Tensor, None], optional):
            Unsupported block-cache scheduling input. Default: ``None``.
        block_idx_last_scheduled_token (Union[Tensor, None], optional):
            Unsupported block-cache scheduling input. Default: ``None``.
        initial_state_idx (Union[Tensor, None], optional): Unsupported
            block-cache scheduling input. Default: ``None``.
        num_computed_tokens (Union[Tensor, None], optional): Unsupported APC
            input. Default: ``None``.
        block_size_to_align (int, optional): Unsupported alignment argument;
            only 0 is accepted. Default: ``0``.
        metadata (object, optional): Unsupported scheduling metadata object.
            Default: ``None``.
        validate_data (bool, optional): Accepted for signature compatibility;
            the operator performs its own validation. Default: ``False``.
        query_start_loc_cpu (Union[list[int], tuple[int], Tensor, None],
            optional): Host copy of ``query_start_loc`` used instead of the
            device tensor. Default: ``None``.
        cache_indices_cpu (Union[list[int], tuple[int], Tensor, None],
            optional): Host copy of ``cache_indices``. Default: ``None``.
        has_initial_state_cpu (Union[list[int], tuple[int], Tensor, None],
            optional): Host copy of ``has_initial_state``.
            Default: ``None``.
        head_num (int, optional): Positive values return the head-split view
            :math:`(B, head\\_num, S, D / head\\_num)` or
            :math:`(head\\_num, T, D / head\\_num)`; ``head_num`` must divide
            ``D`` with a per-head size divisible by 16. Default: ``0``.

    Returns:
        Tensor, FP16/BF16 result with ``x``'s shape, or the head-split shape
        when ``head_num`` is positive.

    Raises:
        ValueError: If ``activation`` is not one of the accepted names,
            ``weight``/``conv_states`` structures or ``x``'s shape and
            ``head_num`` violate the contract, or a 3-D ``x`` is given
            ``query_start_loc``.
        TypeError: If ``weight``/``bias``/``conv_states`` dtype differs from
            ``x``.
        NotImplementedError: If block-cache/APC scheduling arguments are set.
        RuntimeError: If the OPP is unavailable, the input contract is
            violated, ``conv_states`` requires gradients, or the operator
            rejects the descriptors.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> from fla_npu.ops.ascendc import causal_conv1d_fn
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> x = torch.randn((8, 16), dtype=torch.bfloat16)
        >>> w = torch.randn((4, 16), dtype=torch.bfloat16)
        >>> y = causal_conv1d_fn(x, w, None, activation=None,
        ...                      query_start_loc=torch.tensor([0, 8], dtype=torch.int32))
        >>> print(y.shape)
        (8, 16)
    """
    _reject_scheduling(block_idx_first_scheduled_token=block_idx_first_scheduled_token,
                       block_idx_last_scheduled_token=block_idx_last_scheduled_token,
                       initial_state_idx=initial_state_idx,
                       num_computed_tokens=num_computed_tokens, metadata=metadata)
    if block_size_to_align not in (0, None):
        raise NotImplementedError(
            "CausalConv1d block_size_to_align is not supported by the Ascend "
            "operator")
    activation = _activation_name(activation)
    pad_slot_id = _PAD_SLOT_ID if pad_slot_id is None else int(pad_slot_id)
    # The upstream stable wrapper turns a None null_block_id into its own
    # disabled sentinel; keep that mapping explicit here.
    null_block_id = _DISABLED_NULL_BLOCK_ID if null_block_id is None else int(null_block_id)
    # Structural validation belongs to the public Python contract, exactly as the
    # upstream wrapper does it before reaching the operator. Reporting these from
    # inside the pyboost task would surface only at process exit.
    dim = _check_weight_and_state(weight, conv_states)
    if x.dim() not in (2, 3) or x.shape[-1] != dim:
        raise ValueError(
            "x must have shape (total_tokens, dim) or (batch, seqlen, dim) "
            f"with dim={dim}, got {tuple(x.shape)}")
    _check_data_tensors(x, weight, bias, conv_states)
    if x.dim() == 3 and (query_start_loc is not None or query_start_loc_cpu is not None):
        raise ValueError("query_start_loc is not supported for 3D x")
    head_num = int(head_num)
    if head_num < 0 or (head_num > 0 and (dim % head_num != 0 or (dim // head_num) % 16 != 0)):
        raise ValueError("head_num must be 0 or divide dim with a head_dim divisible by 16")
    # conv_states is written in place, so the upstream wrapper refuses a state
    # tensor that requires gradients; mirror that contract before the call.
    if conv_states is not None and conv_states.requires_grad:
        raise RuntimeError(
            "causal_conv1d_fn mutates state tensors in place. Mutable state "
            "tensors must not require gradients; use a functional state API for "
            "training.")
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().fla_npu.causal_conv1d_fn(
        x, weight, bias, conv_states, query_start_loc, cache_indices, has_initial_state, activation,
        pad_slot_id, null_block_id, head_num, _host_ints(query_start_loc_cpu),
        _host_ints(cache_indices_cpu), _host_ints(has_initial_state_cpu)
    )


npu_causal_conv1d_fn = causal_conv1d_fn

__all__ = ["causal_conv1d_fn", "npu_causal_conv1d_fn"]
