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
    r"""Convolve x and update conv_states in place (FN/prefill).

    Note:
        Ascend PyNative only; this raw forward stage has no autograd rule; backward is a separate API.
        Mutable conv_states must not require gradients. Install a compatible fla_npu OPP and configure
        ASCEND_CUSTOM_OPP_PATH before initialization. The shared bridge is prebuilt and loads lazily.

    Args:
        x (Tensor): Dim-last FP16/BF16 input, shape (T, D) or (B, S, D).
        weight (Tensor): Matching dtype, shape (W, D); W in {2, 3, 4}, D divisible by 16.
        bias (Union[Tensor, None]): Matching-dtype bias, shape (D,).
        conv_states (Tensor, optional): Matching-dtype state, shape (N, L, D), L >= W-1; None uses zero history.
        query_start_loc (Tensor, optional): INT32 device offsets of length B+1; required for 2-D x. Default: None.
        cache_indices (Tensor, optional): INT32 device state-row indices of length B. Default: None.
        has_initial_state (Tensor, optional): BOOL/INT32 flags of length B selecting history. Default: None.
        activation (str, optional): silu/swish/none, or None for no activation. Default: "silu".
        pad_slot_id (int, optional): Padding row to skip. Default: -1.
        null_block_id (int, optional): Skip non-negative reserved rows; None disables filtering. Default: 0.
        block_idx_first_scheduled_token (Tensor, optional): Unsupported scheduling input. Default: None.
        block_idx_last_scheduled_token (Tensor, optional): Unsupported scheduling input. Default: None.
        initial_state_idx (Tensor, optional): Unsupported block-cache scheduling input. Default: None.
        num_computed_tokens (Tensor, optional): Unsupported APC scheduling input. Default: None.
        block_size_to_align (int, optional): Alignment argument; only 0 or None accepted. Default: 0.
        metadata (object, optional): Unsupported scheduling input. Default: None.
        validate_data (bool, optional): Compatibility argument; native validation still runs. Default: False.

    Keyword Args:
        query_start_loc_cpu (Union[list[int], tuple[int], Tensor, None]): Host offsets override. Default: None.
        cache_indices_cpu (Union[list[int], tuple[int], Tensor, None]): Host state-row indices. Default: None.
        has_initial_state_cpu (Union[list[int], tuple[int], Tensor, None]): Host history flags. Default: None.
        head_num (int): 0 or a divisor of D with D/head_num divisible by 16. Default: 0.

    Returns:
        Tensor matching x; head_num > 0 returns (B, head_num, S, D/head_num) or (head_num, T, D/head_num).

    Raises:
        ValueError: If activation, shape, head_num or sequence-offset arguments are invalid.
        TypeError: If weight/bias/conv_states dtype differs from x.
        NotImplementedError: If unsupported scheduling arguments are set.
        RuntimeError: If state requires gradients, or the OPP is missing or rejects the inputs.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> from fla_npu.ops.ascendc import causal_conv1d_fn
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> x = ms.mint.zeros((8, 16), dtype=ms.bfloat16)
        >>> w = ms.mint.zeros((4, 16), dtype=ms.bfloat16)
        >>> y = causal_conv1d_fn(x, w, None, activation=None, query_start_loc_cpu=[0, 8])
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
