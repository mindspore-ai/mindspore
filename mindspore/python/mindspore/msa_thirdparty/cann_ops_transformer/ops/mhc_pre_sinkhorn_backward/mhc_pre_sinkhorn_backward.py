"""MindSpore bridge for the native CANN MhcPreSinkhorn backward operator."""


def mhc_pre_sinkhorn_backward(
    grad_hin,
    grad_h_post,
    grad_h_res,
    x,
    phi,
    alpha,
    bias,
    h_pre,
    hc_before_norm,
    inv_rms,
    sum_out,
    norm_out,
    hc_eps=1e-6,
):
    r"""Compute the mHC pre-Sinkhorn backward pass.

    Returns the gradients of the forward
    :math:`\mathrm{MhcPreSinkhorn}(x, \phi, \alpha, \mathrm{bias})` with respect to
    ``x``, ``phi``, ``alpha`` and ``bias``, given the gradients of its three
    outputs (``h_in``, ``h_post``, ``h_res``) and the intermediate values the
    forward pass saved.

    Note:
        Supports Ascend PyNative backward execution only and returns a raw
        gradient tuple; it has no autograd rule of its own. Upstream exposes it as
        the backward half of ``MhcPreSinkhornFunction``. Rank-3 (TND) layouts and
        ``N`` other than 4 are Ascend 950 only and are rejected elsewhere. Requires
        a compatible CANN ops_transformer native package exporting
        ``aclnnMhcPreSinkhornBackward``; a Python wrapping wheel alone is
        insufficient. For custom OPP packages, configure ``ASCEND_CUSTOM_OPP_PATH``
        before starting Python. The common MSAdapter bridge is prebuilt with
        MindSpore and performs no JIT compilation.

    Args:
        grad_hin (Tensor): Gradient of ``h_in``, shape ``(B, S, C)``. Float16 or
            bfloat16.
        grad_h_post (Tensor): Gradient of ``h_post``, shape ``(B, S, N)``. Float32.
        grad_h_res (Tensor): Gradient of ``h_res``, shape ``(B, S, N, N)`` or
            ``(B, S, N*N)``. Float32.
        x (Tensor): Forward input, shape ``(B, S, N, C)``. Float16 or bfloat16,
            matching ``grad_hin``'s dtype.
        phi (Tensor): Forward projection matrix, shape ``(2N+N**2, N*C)``. Float32.
        alpha (Tensor): Forward scale factor, shape ``(3,)``. Float32.
        bias (Tensor): Forward bias, shape ``(2N+N**2,)``. Float32.
        h_pre (Tensor): Saved gate output, shape ``(B, S, N)``. Float32.
        hc_before_norm (Tensor): Saved projection output, shape
            ``(B, S, 2N+N**2)``. Float32.
        inv_rms (Tensor): Saved reciprocal RMS, shape ``(B, S, 1)``. Float32.
        sum_out (Tensor): Saved Sinkhorn row/column sums, shape
            ``(2*sk_iter_count, B, S, N)`` with ``sk_iter_count == 20``. Float32.
        norm_out (Tensor): Saved Sinkhorn normalised matrices, shape
            ``(2*sk_iter_count, B, S, N, N)``. Float32.
        hc_eps (float, optional): Numerical stability value. Default: ``1e-6``.

    Returns:
        tuple of 4 Tensors ``(grad_x, grad_phi, grad_alpha, grad_bias)``.
        ``grad_x`` mirrors ``x`` and follows ``grad_hin``'s dtype; ``grad_phi``
        mirrors ``phi``, ``grad_alpha`` mirrors ``alpha`` and ``grad_bias`` mirrors
        ``bias``, all float32.

    Raises:
        TypeError: If ``hc_eps`` cannot be converted to a float, or an argument
            is not a Tensor.
        ValueError: If ``hc_eps`` is not finite.
        RuntimeError: If the native operator is unavailable, rejects the input
            (dtype, shape or the documented ``N``/``C``/``sk_iter_count``
            constraints), or the native call fails. Rank/dtype/shape consistency
            across the tensors is enforced by the native ACLNN layer, not here.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> from cann_ops_transformer.ops import mhc_pre_sinkhorn_backward
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> b, s, n, c = 1, 4, 4, 128
        >>> x = torch.zeros((b, s, n, c), dtype=torch.bfloat16)
        >>> grad_hin = torch.zeros((b, s, c), dtype=torch.bfloat16)
        >>> grad_x, grad_phi, grad_alpha, grad_bias = mhc_pre_sinkhorn_backward(
        ...     grad_hin,
        ...     torch.zeros((b, s, n), dtype=torch.float32),
        ...     torch.zeros((b, s, n, n), dtype=torch.float32),
        ...     x,
        ...     torch.zeros((n * n + 2 * n, n * c), dtype=torch.float32),
        ...     torch.zeros((3,), dtype=torch.float32),
        ...     torch.zeros((n * n + 2 * n,), dtype=torch.float32),
        ...     torch.zeros((b, s, n), dtype=torch.float32),
        ...     torch.zeros((b, s, n * n + 2 * n), dtype=torch.float32),
        ...     torch.zeros((b, s, 1), dtype=torch.float32),
        ...     torch.zeros((40, b, s, n), dtype=torch.float32),
        ...     torch.zeros((40, b, s, n, n), dtype=torch.float32),
        ... )
        >>> print(grad_x.shape)
        (1, 4, 4, 128)
    """
    import math

    try:
        eps = float(hc_eps)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"hc_eps must be a float, got {type(hc_eps).__name__}") from exc
    if not math.isfinite(eps):
        raise ValueError(f"hc_eps must be finite, got {eps}")
    for name, value in (
        ("grad_hin", grad_hin), ("grad_h_post", grad_h_post), ("grad_h_res", grad_h_res), ("x", x),
        ("phi", phi), ("alpha", alpha), ("bias", bias), ("h_pre", h_pre),
        ("hc_before_norm", hc_before_norm), ("inv_rms", inv_rms), ("sum_out", sum_out),
        ("norm_out", norm_out),
    ):
        if not hasattr(value, "shape") or not hasattr(value, "dtype"):
            raise TypeError(f"{name} must be a Tensor, got {type(value).__name__}")
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().cann_ops_transformer.mhc_pre_sinkhorn_backward(
        grad_hin,
        grad_h_post,
        grad_h_res,
        x,
        phi,
        alpha,
        bias,
        h_pre,
        hc_before_norm,
        inv_rms,
        sum_out,
        norm_out,
        eps,
    )


__all__ = ["mhc_pre_sinkhorn_backward"]
