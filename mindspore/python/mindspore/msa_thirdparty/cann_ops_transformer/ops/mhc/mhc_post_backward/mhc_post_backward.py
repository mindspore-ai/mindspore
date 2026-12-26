"""MindSpore bridge for the native CANN MhcPostBackward operator."""

MAIN_DTYPES = ("float16", "bfloat16")
ACCUMULATOR_DTYPE = "float32"


def _dtype_name(tensor):
    # MindSpore renders dtypes capitalized (``str(ms.float16) == 'Float16'`` and
    # ``str(ms.bfloat16) == 'BFloat16'``), while the documented names are lowercase.
    # Normalize so the allow-lists stay in the operator's own vocabulary.
    return str(tensor.dtype).rsplit(".", maxsplit=1)[-1].lower()


def _check_rank(tensor, name, ranks):
    if tensor.dim() not in ranks:
        raise ValueError(f"{name} must be a 3D (TND) or 4D (BSND) tensor, but got {tensor.dim()}D")


def _check_main_dtype(tensor, name, reference):
    dtype = _dtype_name(tensor)
    if dtype not in MAIN_DTYPES:
        raise TypeError(f"{name} dtype must be float16 or bfloat16, but got {tensor.dtype}")
    if reference is not None and tensor.dtype != reference.dtype:
        raise TypeError(f"{name} dtype must be same as x dtype, but got {tensor.dtype} and {reference.dtype}")


def _check_accumulator_dtype(tensor, name):
    if _dtype_name(tensor) != ACCUMULATOR_DTYPE:
        raise TypeError(f"{name} dtype must be float32, but got {tensor.dtype}")


def _has_h_res(h_res):
    # The upstream wrapper turns h_res=None into a zero-element float32 tensor
    # and the native bridge treats both as "absent" (only the DAV_3510 Ascend
    # 950 path accepts that). Keep the same notion here so the A2/A3 rejection
    # comes from the native operator, not from an earlier Python guard.
    return h_res is not None and h_res.numel() > 0


def _check_inputs(grad_output, x, h_res, h_out, h_post):
    """Mirror the upstream wrapper and ACLNN layer's structural checks.

    Only the chip-independent contract is enforced here: ranks, dtypes, and the
    shape relations between the inputs. The chip-dependent ACLNN gates (the
    hyper-connection count and the head-dimension alignment, which differ
    between Ascend A2/A3 and the DAV_3510 Ascend 950 path) and the optional
    ``h_res`` policy are left to the native operator, so every legal call,
    including the Ascend 950 variants, reaches the provider unchanged.
    """
    _check_rank(x, "x", (3, 4))
    _check_rank(grad_output, "grad_output", (x.dim(),))
    _check_main_dtype(x, "x", None)
    _check_main_dtype(grad_output, "grad_output", x)
    _check_main_dtype(h_out, "h_out", x)
    _check_accumulator_dtype(h_post, "h_post")
    if _has_h_res(h_res):
        _check_accumulator_dtype(h_res, "h_res")
    n = x.shape[-2]
    dim = x.shape[-1]
    expected_x = tuple(x.shape)
    if tuple(grad_output.shape) != expected_x:
        raise ValueError(f"grad_output must have shape {expected_x}, but got {tuple(grad_output.shape)}")
    if _has_h_res(h_res):
        expected_h_res = tuple(x.shape[:-1]) + (n,)
        if tuple(h_res.shape) != expected_h_res:
            raise ValueError(f"h_res must have shape {expected_h_res}, but got {tuple(h_res.shape)}")
    expected_h_out = tuple(x.shape[:-2]) + (dim,)
    if tuple(h_out.shape) != expected_h_out:
        raise ValueError(f"h_out must have shape {expected_h_out}, but got {tuple(h_out.shape)}")
    expected_h_post = tuple(x.shape[:-1])
    if tuple(h_post.shape) != expected_h_post:
        raise ValueError(f"h_post must have shape {expected_h_post}, but got {tuple(h_post.shape)}")


def mhc_post_backward(grad_output, x, h_res, h_out, h_post):
    r"""Run the MHC (Manifold-Constrained Hyper-Connection) Post mapping backward on Ascend.

    The operator differentiates the MHC post mapping that mixes the previous
    layer output ``h_out`` through ``h_post`` and each hyper-connection channel
    of ``x`` through ``h_res``, then adds the residual connection.

    Args:
        grad_output (Tensor): FP16/BF16 gradient of the mixed output, shaped
            :math:`(T, n, D)` or :math:`(B, S, n, D)`.
        x (Tensor): FP16/BF16 input of the forward post mapping, shaped
            :math:`(T, n, D)` or :math:`(B, S, n, D)`. On Ascend A2/A3 the native
            operator requires ``n == 4`` and a 128-aligned ``D``; Ascend 950 also
            accepts ``n`` in ``{4, 6, 8}``. Those chip-dependent gates are owned
            by the native operator, not enforced here.
        h_res (Tensor): FP32 residual connection matrix, shaped
            :math:`(T, n, n)` or :math:`(B, S, n, n)`. Optional: either ``None``
            or a zero-element FP32 tensor means "no residual matrix", which only
            Ascend 950 accepts; Ascend A2/A3 rejects it inside the native
            operator.
        h_out (Tensor): FP16/BF16 layer output, shaped :math:`(T, D)` or
            :math:`(B, S, D)`.
        h_post (Tensor): FP32 post mapping matrix, shaped :math:`(T, n)` or
            :math:`(B, S, n)`.

    Returns:
        Tuple[Tensor, Tensor, Tensor, Tensor]: gradients of ``x``, ``h_res``,
        ``h_out`` and ``h_post``. ``grad_x`` follows ``x``, ``grad_h_res`` is
        FP32, ``grad_h_out`` follows ``h_out`` and ``grad_h_post`` is FP32.

    Raises:
        TypeError: If a dtype is outside the documented set or a main input
            dtype differs from ``x``.
        ValueError: If a rank or shape violates the operator contract.
        RuntimeError: If the shared bridge or the installed CANN operator is
            unavailable, or the native operator rejects the input, including a
            chip-dependent violation such as a missing ``h_res``, ``n != 4``
            (A2/A3) or a non-128-aligned ``D`` on Ascend A2/A3.

    Note:
        Only Ascend PyNative raw backward execution is provided; this gradient
        stage has no autograd rule of its own and higher-order gradients are
        not covered.
        ``h_res`` is optional only on Ascend 950 (the provider gates that on
        ``DAV_3510``); on Ascend A2/A3 it is required and the native operator
        itself rejects a missing ``h_res``. The adapter forwards the absence
        unchanged instead of pre-empting it, so the Ascend 950 contract stays
        reachable and A2/A3 users see the provider's own error.
        The operator ships with the CANN ``ops-transformer`` package; a Python
        wrapping wheel alone does not supply the kernel device libraries.
        The shared MSAdapter bridge is prebuilt with MindSpore and loaded on
        first use.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import numpy as np
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> from cann_ops_transformer import mhc_post_backward
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> grad_output = torch.zeros((2, 4, 128), dtype=torch.float32).astype(torch.float16)
        >>> x = torch.zeros((2, 4, 128), dtype=torch.float32).astype(torch.float16)
        >>> h_res = torch.zeros((2, 4, 4), dtype=torch.float32)
        >>> h_out = torch.zeros((2, 128), dtype=torch.float32).astype(torch.float16)
        >>> h_post = torch.zeros((2, 4), dtype=torch.float32)
        >>> grads = mhc_post_backward(grad_output, x, h_res, h_out, h_post)
        >>> print([tuple(g.shape) for g in grads])
        [(2, 4, 128), (2, 4, 4), (2, 128), (2, 4)]
    """
    from mindspore.msa_thirdparty._extension import load_extension

    _check_inputs(grad_output, x, h_res, h_out, h_post)
    outputs = load_extension().cann_ops_transformer.mhc_post_backward(grad_output, x, h_res, h_out, h_post)
    return tuple(outputs)


__all__ = ["mhc_post_backward"]
