"""MindSpore bridge for the native CANN MhcPost operator."""

MAIN_DTYPES = ("float16", "bfloat16")
ACCUMULATOR_DTYPE = "float32"


def _dtype_name(tensor):
    # ``str(ms.float16)`` is "Float16" while ``repr`` is "mindspore.float16";
    # the lower-case spelling is the stable one used by the contract checks.
    return repr(tensor.dtype).rsplit(".", maxsplit=1)[-1]


def _check_rank(tensor, name, ranks):
    if tensor.dim() not in ranks:
        raise ValueError(f"{name} must be a 3D (TND) or 4D (BSND) tensor, but got {tensor.dim()}D")


def _check_main_dtype(tensor, name, reference=None):
    dtype = _dtype_name(tensor)
    if dtype not in MAIN_DTYPES:
        raise TypeError(f"{name} dtype must be float16 or bfloat16, but got {tensor.dtype}")
    if reference is not None and tensor.dtype != reference.dtype:
        raise TypeError(f"{name} dtype must be same as x dtype, but got {tensor.dtype} and {reference.dtype}")


def _check_accumulator_dtype(tensor, name):
    if _dtype_name(tensor) != ACCUMULATOR_DTYPE:
        raise TypeError(f"{name} dtype must be float32, but got {tensor.dtype}")


def _check_inputs(x, h_res, h_out, h_post):
    """Validate common tensor relationships; leave SoC limits to CANN.

    The native provider selects A2/A3 versus A5 constraints. In particular,
    missing h_res, N != 4 and unaligned D are valid A5 calls. Duplicating the
    A2 checks here would reject them before the existing optional-input bridge.
    """
    _check_rank(x, "x", (3, 4))
    _check_main_dtype(x, "x")
    _check_main_dtype(h_out, "h_out", x)
    _check_accumulator_dtype(h_post, "h_post")
    n = x.shape[-2]
    dim = x.shape[-1]
    if h_res is not None:
        _check_rank(h_res, "h_res", (x.dim(),))
        _check_accumulator_dtype(h_res, "h_res")
        expected_h_res = tuple(x.shape[:-1]) + (n,)
        if tuple(h_res.shape) != expected_h_res:
            raise ValueError(f"h_res must have shape {expected_h_res}, but got {tuple(h_res.shape)}")
    expected_h_out = tuple(x.shape[:-2]) + (dim,)
    if tuple(h_out.shape) != expected_h_out:
        raise ValueError(f"h_out must have shape {expected_h_out}, but got {tuple(h_out.shape)}")
    expected_h_post = tuple(x.shape[:-1])
    if tuple(h_post.shape) != expected_h_post:
        raise ValueError(f"h_post must have shape {expected_h_post}, but got {tuple(h_post.shape)}")


def mhc_post(x, h_res, h_out, h_post):
    r"""Run the MHC (Manifold-Constrained Hyper-Connection) Post mapping on Ascend.

    The operator first applies the residual mapping through ``h_res`` and the
    post mapping of the previous layer output ``h_out`` through ``h_post``, then
    adds the residual connection:

    .. math::

        x_{l+1}[i, :] = H_{t}^{post}[i] \cdot h_{l}^{out}[:]
                        + \sum_{j=0}^{n-1} H_{l}^{res}[j, i] \cdot x_{l}[j, :]

    Args:
        x (Tensor): FP16/BF16 current-layer input, shaped :math:`(T, n, D)` or
            :math:`(B, S, n, D)`. ``n`` is ``4`` and ``D`` must satisfy ``0 < D < 100000``
            and be 128-aligned on Ascend A2/A3.
        h_res (Union[Tensor, None]): FP32 residual connection matrix, shaped
            :math:`(T, n, n)` or :math:`(B, S, n, n)`. Required on Ascend A2/A3.
        h_out (Tensor): FP16/BF16 previous-layer output, shaped :math:`(T, D)`
            or :math:`(B, S, D)`. Its dtype must equal ``x``'s dtype.
        h_post (Tensor): FP32 post mapping matrix, shaped :math:`(T, n)` or
            :math:`(B, S, n)`.

    Returns:
        Tensor, with the same dtype and shape as ``x``.

    Raises:
        TypeError: If a dtype is outside the documented set or a main input
            dtype differs from ``x``.
        ValueError: If a rank or shape violates the operator contract.
        RuntimeError: If the shared bridge or the installed CANN operator is
            unavailable, or the native operator rejects chip-specific constraints.

    Note:
        Only Ascend PyNative raw forward execution is provided; this raw forward
        stage has no autograd rule of its own. Upstream exposes a separate
        ``mhc_post_backward`` for the gradient, which is a different public
        interface and is not covered here.
        ``h_res`` may be ``None`` only on Ascend 950 (the provider gates that on
        ``DAV_3510``); on Ascend A2/A3 a missing ``h_res`` is rejected instead of
        silently degrading to a direct residual connection.
        The operator ships with the CANN ``ops-transformer`` package; a Python
        wrapping wheel alone does not supply the kernel device libraries.
        The shared MSAdapter bridge is prebuilt with MindSpore and loaded on
        first use; it is not a complete MindSpore wheel build.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> from cann_ops_transformer import mhc_post
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> x = torch.zeros((2, 4, 128), dtype=torch.float32).astype(torch.float16)
        >>> h_res = torch.zeros((2, 4, 4), dtype=torch.float32)
        >>> h_out = torch.zeros((2, 128), dtype=torch.float32).astype(torch.float16)
        >>> h_post = torch.zeros((2, 4), dtype=torch.float32)
        >>> y = mhc_post(x, h_res, h_out, h_post)
        >>> print(tuple(y.shape))
        (2, 4, 128)
    """
    from mindspore.msa_thirdparty._extension import load_extension

    _check_inputs(x, h_res, h_out, h_post)
    return load_extension().cann_ops_transformer.mhc_post(x, h_res, h_out, h_post)


__all__ = ["mhc_post"]
