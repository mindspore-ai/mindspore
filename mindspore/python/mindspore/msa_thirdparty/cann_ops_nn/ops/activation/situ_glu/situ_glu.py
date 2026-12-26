"""MindSpore bridge for the native CANN SiTU gated linear unit."""


def situ_glu(x, *, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True):
    r"""Apply the SiTU gated linear unit along an even-sized axis.

    Split `x` into two equal halves along `dim`. The gate is the first half
    if `activate_left` is True, and the second half otherwise. For gate `g`
    and the other half `u`, compute
    :math:`y = \beta \tanh(g / \beta) \operatorname{sigmoid}(g) u`.
    If `linear_beta` is positive, replace `u` by
    :math:`\mathrm{linear\_beta} \tanh(u / \mathrm{linear\_beta})` first.

    Note:
        Supports Ascend PyNative forward execution only. This raw forward
        API has no autograd rule; upstream exposes a separate ``situ_glu_grad``.
        Requires a compatible CANN ops-nn native package exporting
        ``aclnnSituGlu``. A Python wrapping wheel alone is insufficient.
        For custom OPP packages, configure ``ASCEND_CUSTOM_OPP_PATH`` before
        starting Python. The common MSAdapter bridge is prebuilt with MindSpore.

    Args:
        x (Tensor): Float16, bfloat16 or float32 input of rank 1 to 8.
            Its size along `dim` must be even. Non-contiguous tensors are supported.

    Keyword Args:
        dim (int, optional): Splitting axis, in ``[-x.ndim, x.ndim)``. Default: ``-1``.
        beta (float, optional): SiTU scale. A nonzero value is recommended. Default: ``1.0``.
        linear_beta (float, optional): Scale of the optional transform of the other half.
            The transform is enabled only for positive values. Default: ``0.0``.
        activate_left (bool, optional): Whether to activate the first half. Default: ``True``.

    Returns:
        Tensor, with the same dtype and rank as `x`, and half its size along `dim`.

    Raises:
        TypeError: If an argument cannot be converted to the required native type.
        RuntimeError: If the input Tensor is undefined, the rank, axis or split size
            is invalid, or the native
            operator is unavailable or rejects the input.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> from cann_ops_nn import situ_glu
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> x = torch.zeros((2, 8), dtype=torch.float32)
        >>> print(situ_glu(x, beta=4.0, linear_beta=25.0).shape)
        (2, 4)
    """
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().cann_ops_nn.situ_glu(x, dim, beta, linear_beta, activate_left)


__all__ = ["situ_glu"]
