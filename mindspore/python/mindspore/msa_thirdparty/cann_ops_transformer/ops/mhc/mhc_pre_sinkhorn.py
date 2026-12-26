"""MindSpore bridge for the CANN Transformer MHC pre-Sinkhorn operator."""


def mhc_pre_sinkhorn(x, phi, alpha, bias, hc_mult, num_iters, hc_eps=1e-6, norm_eps=1e-6):
    r"""Run the fused MHC pre and Sinkhorn transform.

    Normalize ``x`` by its RMS scale, project it with ``phi`` into the
    pre/post/residual coefficient groups, then run ``num_iters`` Sinkhorn
    iterations over the residual matrix. Returns the Attention/MLP input
    ``hin``, the pre-Sinkhorn post matrix ``hPost`` and the doubly-stochastic
    residual matrix ``hRes``.

    Note:
        Supports Ascend PyNative forward execution only. This raw forward API
        has no autograd rule; upstream exposes a separate
        ``mhc_pre_sinkhorn_backward`` operator for gradients. Requires a
        compatible CANN ops-transformer native package exporting
        ``aclnnMhcPreSinkhorn``. A Python wrapping wheel alone is insufficient.
        For custom OPP packages, configure ``ASCEND_CUSTOM_OPP_PATH`` before
        starting Python. The common MSAdapter bridge is prebuilt with MindSpore.

        Autograd difference (this is a known, intentional gap, see D1): upstream
        ``cann_ops_transformer.mhc_pre_sinkhorn`` switches to an
        ``autograd.Function`` when any input has ``requires_grad=True`` and returns
        differentiable outputs. This adapter always runs the forward-only ACLNN
        path: ``requires_grad`` is accepted but the three returned tensors keep
        ``requires_grad=False`` and carry no ``grad_fn``, so calling ``backward()``
        on them raises instead of producing input gradients. Do not use it as a
        differentiable stage until the separate backward operator is wired in.

    Args:
        x (Tensor): float16 or bfloat16 input. On Ascend910B/A2 it must be rank-4
            ``(B, S, N, C)``; ``N`` must equal `hc_mult` and the tail axis ``C``
            must be a multiple of 128 in ``[1, 100000]`` (the ACLNN parameter check
            rejects a non-aligned or out-of-range ``C``). Rank-3 ``(T, N, C)`` is
            accepted by the adapter's shape logic but is only executable on
            Ascend950/960DT, where it is rejected on A2 by the native provider.
        phi (Tensor): float32 projection weights, shape ``(N*N+2*N, N*C)``.
        alpha (Tensor): float32 scale factors, shape ``(3,)``.
        bias (Tensor): float32 bias, shape ``(N*N+2*N,)``.
        hc_mult (int): Number of residual streams. Currently only ``4`` is supported.
        num_iters (int): Sinkhorn iteration count. Currently only ``20`` is supported.

    Keyword Args:
        hc_eps (float, optional): Sinkhorn numerical epsilon. Default: ``1e-6``.
        norm_eps (float, optional): RMS normalization epsilon. Default: ``1e-6``.

    Returns:
        tuple[Tensor, Tensor, Tensor]: ``(hin, hPost, hRes)`` where ``hin`` follows
        `x`'s dtype with shape ``(B, S, C)``, and ``hPost``/``hRes`` are float32 with
        shapes ``(B, S, N)`` and ``(B, S, N*N)``.

    Raises:
        TypeError: If an argument cannot be converted to the required native type.
        RuntimeError: If an input Tensor is undefined or the native operator is
            unavailable or rejects the input.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> from cann_ops_transformer import mhc_pre_sinkhorn
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> b, s, n, c = 1, 2, 4, 4096
        >>> x = torch.zeros((b, s, n, c), dtype=torch.bfloat16)
        >>> phi = torch.zeros((n * n + 2 * n, n * c), dtype=torch.float32)
        >>> alpha = torch.ones((3,), dtype=torch.float32)
        >>> bias = torch.zeros((n * n + 2 * n,), dtype=torch.float32)
        >>> hin, h_post, h_res = mhc_pre_sinkhorn(x, phi, alpha, bias, n, 20)
        >>> print(hin.shape, h_post.shape, h_res.shape)
        (1, 2, 4096) (1, 2, 4) (1, 2, 16)
    """
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().cann_ops_transformer.mhc_pre_sinkhorn(
        x, phi, alpha, bias, hc_mult, num_iters, hc_eps, norm_eps
    )


__all__ = ["mhc_pre_sinkhorn"]
