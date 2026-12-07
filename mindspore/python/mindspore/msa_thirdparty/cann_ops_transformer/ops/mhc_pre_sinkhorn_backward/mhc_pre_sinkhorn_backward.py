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
    r"""Compute gradients of MhcPreSinkhorn with respect to x, phi, alpha and bias.

    Note:
        Ascend PyNative only; this raw backward stage has no autograd rule.
        Rank-3 TND and N != 4 require Ascend 950. Install a native package exporting
        ``aclnnMhcPreSinkhornBackward``; the Python wrapper alone is insufficient.
        Configure custom OPP paths before Python starts. The shared bridge is prebuilt without JIT.

    Args:
        grad_hin (Tensor): FP16/BF16 gradient of h_in, shape (B, S, C).
        grad_h_post (Tensor): FP32 gradient of h_post, shape (B, S, N).
        grad_h_res (Tensor): FP32 gradient of h_res, shape (B, S, N, N) or (B, S, N*N).
        x (Tensor): Forward input, shape (B, S, N, C), matching grad_hin's dtype.
        phi (Tensor): FP32 projection matrix, shape (2N+N**2, N*C).
        alpha (Tensor): FP32 forward scale, shape (3,).
        bias (Tensor): FP32 forward bias, shape (2N+N**2,).
        h_pre (Tensor): FP32 saved gates, shape (B, S, N).
        hc_before_norm (Tensor): FP32 saved projection, shape (B, S, 2N+N**2).
        inv_rms (Tensor): FP32 saved reciprocal RMS, shape (B, S, 1).
        sum_out (Tensor): FP32 saved sums, shape (40, B, S, N); sk_iter_count must be 20.
        norm_out (Tensor): FP32 saved matrices, shape (40, B, S, N, N).
        hc_eps (float, optional): Finite stability value. Default: 1e-6.

    Returns:
        tuple[Tensor], (grad_x, grad_phi, grad_alpha, grad_bias), matching input shapes.
        grad_x follows grad_hin's dtype; the remaining three outputs are FP32.

    Raises:
        TypeError: If hc_eps is not float-convertible or an input is not a Tensor.
        ValueError: If hc_eps is not finite.
        RuntimeError: If the native API is unavailable or rejects shapes, dtypes or constraints.
            Cross-input rank/dtype/shape validation belongs to the native ACLNN layer.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> from cann_ops_transformer.ops import mhc_pre_sinkhorn_backward
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> def zeros(shape, dtype=ms.float32):
        ...     return ms.mint.zeros(shape, dtype=dtype)
        >>> x = zeros((1, 4, 4, 128), ms.bfloat16)
        >>> grads = mhc_pre_sinkhorn_backward(
        ...     zeros((1, 4, 128), ms.bfloat16), zeros((1, 4, 4)), zeros((1, 4, 4, 4)),
        ...     x, zeros((24, 512)), zeros((3,)), zeros((24,)), zeros((1, 4, 4)),
        ...     zeros((1, 4, 24)), zeros((1, 4, 1)), zeros((40, 1, 4, 4)), zeros((40, 1, 4, 4, 4)))
        >>> print(grads[0].shape)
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
