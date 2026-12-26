"""MindSpore bridge for the CANN transformer block-attention residuals fusion."""

DEFAULT_NORM_EPS = 1.0e-6


def block_attention_residuals(partial_block, block_res, proj_weight, norm_weight, valid_block_num=-1,
                              norm_eps=DEFAULT_NORM_EPS):
    r"""Fuse completed residual blocks with the current residual through depth attention.

    The concatenated rows are `block_res` followed by `partial_block` as the last
    row. Each row is RMS-normalized, scored with ``norm_weight * proj_weight``,
    mixed by a softmax over the rows and combined with the **original** values:

    .. math::
        v_{t,i,h} = \begin{cases} block\_res_{t,i,h} & i < N \\ partial\_block_{t,h} & i = N \end{cases}

        inv\_rms_{t,i} = 1 / \sqrt{\frac{1}{H}\sum_{h} v_{t,i,h}^2 + norm\_eps}

        probs_{t,i} = softmax_i\left(\sum_h v_{t,i,h} \, inv\_rms_{t,i} \, norm\_weight_h \, proj\_weight_{0,h}\right)

        hidden\_states_{t,h} = \sum_i probs_{t,i} \, v_{t,i,h}

    Note:
        Supports Ascend PyNative forward execution only. This raw forward API has
        no autograd rule; upstream exposes the separate public API
        ``cann_ops_transformer.block_attention_residuals_backward`` for training
        and it is not part of this adapter. Requires a compatible CANN component
        exporting ``aclnnBlockAttentionResiduals`` (``libopapi_transformer.so``);
        a Python wrapping wheel alone is insufficient. For a custom OPP, configure
        ``ASCEND_CUSTOM_OPP_PATH`` before starting Python. The shared MSAdapter
        bridge is prebuilt with MindSpore and loaded on first use.

    Args:
        partial_block (Tensor): Float16, bfloat16 or float32 tensor of shape
            :math:`(T, H)`, used as the last concatenated row.
        block_res (Tensor): Tensor of shape :math:`(T, N, H)` with the same dtype,
            the first ``N`` rows of the fusion.
        proj_weight (Tensor): Projection weight of shape :math:`(H)` or
            :math:`(1, H)`, same dtype.
        norm_weight (Tensor): RMS scale of shape :math:`(H)`, same dtype.

    Keyword Args:
        valid_block_num (int, optional): Reserved attribute; it must be ``-1``
            (use ``N``) or equal to ``N``. Default: ``-1``.
        norm_eps (float, optional): Positive RMS stability term. Default: ``1e-6``.

    Returns:
        Tensor, the :math:`(T, H)` weighted fusion with the input dtype.

    Raises:
        TypeError: If an argument cannot be converted to the required native type.
        RuntimeError: If a Tensor is undefined, dtypes or shapes violate the
            contract, ``valid_block_num``/``norm_eps`` are out of range, or the
            native operator is unavailable or rejects the call.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import msadapter as torch
        >>> from cann_ops_transformer import block_attention_residuals
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> partial = torch.ones((2, 64), dtype=torch.float32)
        >>> history = torch.ones((2, 4, 64), dtype=torch.float32)
        >>> proj = torch.ones((1, 64), dtype=torch.float32)
        >>> norm = torch.ones((64,), dtype=torch.float32)
        >>> print(block_attention_residuals(partial, history, proj, norm).shape)
        (2, 64)
    """
    from mindspore.msa_thirdparty._extension import load_extension

    return load_extension().cann_ops_transformer.block_attention_residuals(
        partial_block, block_res, proj_weight, norm_weight, valid_block_num, norm_eps)


__all__ = ["block_attention_residuals"]
