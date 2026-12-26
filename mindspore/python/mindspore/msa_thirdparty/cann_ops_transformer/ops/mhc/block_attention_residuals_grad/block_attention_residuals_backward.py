"""MindSpore bridge for the native CANN BlockAttentionResidualsGrad operator."""

DEFAULT_VALID_BLOCK_NUM = -1
MAX_BLOCK_NUM = 128
# The installed CANN 9.3.0-beta.1 libopapi_transformer provider is stricter than
# both the upstream README prose and the frozen op_host source: it rejects any
# token count below 64 and any hidden size outside [2048, 500000]
# (invalid-argument EZ0026). Both are enforced here so callers get a clear error
# instead of a native launch failure.
MIN_TOKEN_NUM = 64
MIN_HIDDEN_SIZE = 2048
MAX_HIDDEN_SIZE = 500000
MAIN_DTYPES = ("float16", "bfloat16", "float32")


def _dtype_name(tensor):
    # MindSpore renders dtypes capitalized (``str(ms.float32) == 'Float32'``),
    # while the documented names are lowercase. Normalize so the allow-lists
    # stay in the operator's own vocabulary.
    return str(tensor.dtype).rsplit(".", maxsplit=1)[-1].lower()


def _check_rank(tensor, name, expected):
    if tensor.dim() != expected:
        raise ValueError(f"{name} must be a {expected}D tensor, but got {tensor.dim()}D")


def _check_inputs(partial_block, block_res, proj_weight, norm_weight, grad_hidden_states, inv_norm, probs,
                  valid_block_num):
    """Mirror the upstream wrapper's dimension/dtype/shape/attribute checks."""
    _check_rank(partial_block, "partial_block", 2)
    _check_rank(block_res, "block_res", 3)
    _check_rank(proj_weight, "proj_weight", 2)
    _check_rank(norm_weight, "norm_weight", 1)
    _check_rank(grad_hidden_states, "grad_hidden_states", 2)
    _check_rank(inv_norm, "inv_norm", 2)
    _check_rank(probs, "probs", 2)
    main = (("partial_block", partial_block), ("block_res", block_res), ("proj_weight", proj_weight),
            ("norm_weight", norm_weight), ("grad_hidden_states", grad_hidden_states))
    for name, tensor in main:
        if _dtype_name(tensor) not in MAIN_DTYPES:
            raise TypeError(f"{name} dtype must be float16/bfloat16/float32, but got {tensor.dtype}")
    for name, tensor in main[1:]:
        if tensor.dtype != partial_block.dtype:
            raise TypeError(f"{name} dtype must be same as partial_block dtype, but got {tensor.dtype} "
                            f"and {partial_block.dtype}")
    for name, tensor in (("inv_norm", inv_norm), ("probs", probs)):
        if _dtype_name(tensor) != "float32":
            raise TypeError(f"{name} dtype must be float32, but got {tensor.dtype}")
    token_num = partial_block.shape[0]
    hidden_size = partial_block.shape[1]
    block_num = block_res.shape[1]
    if block_res.shape[0] != token_num or block_res.shape[2] != hidden_size:
        raise ValueError(f"block_res must have shape [{token_num}, {block_num}, {hidden_size}], but got "
                         f"{block_res.shape}")
    if tuple(proj_weight.shape) != (1, hidden_size):
        raise ValueError(f"proj_weight must have shape [1, {hidden_size}], but got {proj_weight.shape}")
    if norm_weight.shape[0] != hidden_size:
        raise ValueError(f"norm_weight must have shape [{hidden_size}], but got {norm_weight.shape}")
    if tuple(grad_hidden_states.shape) != (token_num, hidden_size):
        raise ValueError(f"grad_hidden_states must have shape [{token_num}, {hidden_size}], but got "
                         f"{grad_hidden_states.shape}")
    for name, tensor in (("inv_norm", inv_norm), ("probs", probs)):
        if tuple(tensor.shape) != (token_num, block_num + 1):
            raise ValueError(f"{name} must have shape [{token_num}, {block_num + 1}], but got {tensor.shape}")
    if token_num < MIN_TOKEN_NUM:
        raise ValueError(f"partial_block.shape[0] must be >= {MIN_TOKEN_NUM}, but got {token_num}")
    if not MIN_HIDDEN_SIZE <= hidden_size <= MAX_HIDDEN_SIZE:
        raise ValueError(f"partial_block.shape[1] must be in [{MIN_HIDDEN_SIZE}, {MAX_HIDDEN_SIZE}], but got "
                         f"{hidden_size}")
    if not 0 <= block_num <= MAX_BLOCK_NUM:
        raise ValueError(f"block_res.shape[1] must be in [0, {MAX_BLOCK_NUM}], but got {block_num}")
    if valid_block_num != DEFAULT_VALID_BLOCK_NUM and valid_block_num != block_num:
        raise ValueError(f"valid_block_num must be {DEFAULT_VALID_BLOCK_NUM} or block_res.shape[1], but got "
                         f"{valid_block_num}")


def block_attention_residuals_backward(
    partial_block,
    block_res,
    proj_weight,
    norm_weight,
    grad_hidden_states,
    inv_norm,
    probs,
    *,
    valid_block_num=DEFAULT_VALID_BLOCK_NUM,
):
    r"""Run BlockAttentionResidualsGrad on Ascend.

    The operator fuses softmax backward, RMS-normalization backward and the
    attention weighted-sum backward, producing the four gradients saved by the
    BlockAttentionResiduals forward operator.

    Args:
        partial_block (Tensor): FP16/BF16/FP32 tensor of shape :math:`(T, H)`,
            where ``T`` must be at least 64 and ``H`` must be in
            ``[2048, 500000]``.
        block_res (Tensor): FP16/BF16/FP32 tensor of shape :math:`(T, N, H)`.
        proj_weight (Tensor): FP16/BF16/FP32 tensor of shape :math:`(1, H)`.
        norm_weight (Tensor): FP16/BF16/FP32 tensor of shape :math:`(H,)`.
        grad_hidden_states (Tensor): FP16/BF16/FP32 tensor of shape :math:`(T, H)`.
        inv_norm (Tensor): FP32 tensor of shape :math:`(T, N+1)`.
        probs (Tensor): FP32 tensor of shape :math:`(T, N+1)`.

    Keyword Args:
        valid_block_num (int, optional): Reserved attribute. Only
            ``-1`` or ``block_res.shape[1]`` is accepted. Default: ``-1``.

    Returns:
        Tuple[Tensor, Tensor, Tensor, Tensor]: gradients of ``partial_block``,
        ``block_res``, ``proj_weight`` and ``norm_weight`` with shapes and
        dtypes identical to the corresponding inputs.

    Raises:
        TypeError: If a dtype is outside the documented set or a main input
            dtype differs from ``partial_block``.
        ValueError: If a rank, shape or ``valid_block_num`` value violates the
            operator contract.
        RuntimeError: If the shared bridge or the installed CANN operator is
            unavailable, or the native operator rejects the input.

    Note:
        The installed CANN provider requires ``T >= 64``, ``H`` in
        ``[2048, 500000]`` and always FP32 ``inv_norm``/``probs``; all three are
        enforced here before the native call. Host-resident inputs are dispatched
        by the shared bridge, matching the MSAdapter call path.
        Only Ascend PyNative execution is provided; this is a raw backward
        (gradient) stage with no autograd rule of its own.
        The operator ships with the CANN ``ops-transformer`` package; a Python
        wrapping wheel alone does not supply the kernel device libraries.
        The shared MSAdapter bridge is prebuilt with MindSpore and loaded on
        first use.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import numpy as np
        >>> import mindspore as ms
        >>> from cann_ops_transformer import block_attention_residuals_backward
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> p = ms.Tensor(np.zeros((64, 2048), np.float32), ms.float32)
        >>> r = ms.Tensor(np.zeros((64, 4, 2048), np.float32), ms.float32)
        >>> w = ms.Tensor(np.zeros((1, 2048), np.float32), ms.float32)
        >>> n = ms.Tensor(np.zeros((2048,), np.float32), ms.float32)
        >>> g = ms.Tensor(np.zeros((64, 2048), np.float32), ms.float32)
        >>> i = ms.Tensor(np.zeros((64, 5), np.float32), ms.float32)
        >>> s = ms.Tensor(np.zeros((64, 5), np.float32), ms.float32)
        >>> grads = block_attention_residuals_backward(p, r, w, n, g, i, s)
        >>> print([tuple(x.shape) for x in grads])
        [(64, 2048), (64, 4, 2048), (1, 2048), (2048,)]
    """
    from mindspore.msa_thirdparty._extension import load_extension

    _check_inputs(partial_block, block_res, proj_weight, norm_weight, grad_hidden_states, inv_norm, probs,
                  valid_block_num)
    outputs = load_extension().cann_ops_transformer.block_attention_residuals_backward(
        partial_block, block_res, proj_weight, norm_weight, grad_hidden_states, inv_norm, probs,
        int(valid_block_num)
    )
    return tuple(outputs)


block_attention_residuals_grad = block_attention_residuals_backward

__all__ = ["block_attention_residuals_backward", "block_attention_residuals_grad"]
