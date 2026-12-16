mindspore.mint.npu.npu_fusion_attention
=======================================

.. py:function:: mindspore.mint.npu.npu_fusion_attention(query, key, value, head_num, input_layout, pse=None, padding_mask=None, atten_mask=None, scale=1.0, keep_prob=1.0, pre_tockens=2147483647, next_tockens=2147483647, inner_precise=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False, softmax_layout="", sink=None, dropout_mask=None, seed=0, offset=0)

    Fused multi-head attention for large language models on Ascend devices.

    The operator combines the query/key/value projection scaling, the optional attention mask, the optional dropout
    application and the softmax normalization into a single kernel. The auxiliary statistics needed by the backward
    pass, together with the dropout random state, are returned as well.

    .. math::
        attention = \operatorname{softmax}(query \cdot key^T \cdot scale) \cdot value

    .. note::
        Only Ascend PyNative execution is supported. The first-order gradients of `query`, `key`, `value`, `pse` and
        `sink` are supported; higher-order gradients are not supported. Only `attention_out` is differentiable, the
        other outputs are auxiliary tensors. Float64 inputs are not supported.
        On Ascend 950 chips the `sink` parameter is not supported yet and is ignored, which matches torch_npu.
        On Ascend 950 chips the backward kernel does not compute the `pse` gradient, so the returned `pse` gradient
        is an uncomputed buffer; this matches torch_npu on the same chip.
        `gen_mask_parallel` and `sync` are accepted for signature compatibility with torch_npu; the Ascend kernels
        manage the dropout mask generation internally, so the two values do not change the behavior.

    Args:
        query (Tensor): Query tensor of shape :math:`(B, S_0, H)` / :math:`(S_0, B, H)` for 3-D inputs and
            :math:`(B, N, S_0, D)` / :math:`(B, S_0, N, D)` for 4-D inputs. Supported dtypes are float16, bfloat16
            and float32.
        key (Tensor): Key tensor with the same dtype as `query`. Its shape follows `input_layout`.
        value (Tensor): Value tensor with the same dtype as `query`. Its shape follows `input_layout`.
        head_num (int): Number of attention heads. Must be greater than 0.
        input_layout (str): Layout of `query`, `key` and `value`. The value is case-insensitive and must be one of
            ``BSH``, ``SBH``, ``BNSD``, ``BSND`` and ``TND``.
        pse (Tensor, optional): Positional encoding added to the raw attention scores before scaling, so the scores
            become :math:`(query \cdot key^T + pse) \cdot scale`. The supported shapes are
            :math:`(B, N, S_0, S_1)` and :math:`(1, N, S_0, S_1)`. Default: ``None``.
        padding_mask (Tensor, optional): Padding mask with dtype bool or uint8 that marks the padded positions, whose
            result is forwarded to the fused kernel unchanged together with `atten_mask`. Default: ``None``.
        atten_mask (Tensor, optional): Attention mask with dtype bool or uint8. Default: ``None``.
        scale (float, optional): Scaling factor applied to the attention scores. Default: ``1.0``.
        keep_prob (float, optional): Keep probability of the dropout, in range :math:`(0, 1]`. A value of ``1.0``
            disables dropout. Default: ``1.0``.
        pre_tockens (int, optional): Number of tokens to the left of the current token. Default: ``2147483647``.
        next_tockens (int, optional): Number of tokens to the right of the current token. Default: ``2147483647``.
        inner_precise (int, optional): Precision mode of the internal computation. Default: ``0``.
        prefix (list[int], optional): Prefix sequence lengths used by the prefix sparse mode. Default: ``None``.
        actual_seq_qlen (list[int], optional): Cumulative sequence lengths of `query`, required by the ``TND``
            layout. Default: ``None``.
        actual_seq_kvlen (list[int], optional): Cumulative sequence lengths of `key` and `value`, required by the
            ``TND`` layout. Default: ``None``.
        sparse_mode (int, optional): Sparse mode of the attention mask. Default: ``0``.
        gen_mask_parallel (bool, optional): Reserved flag for torch_npu signature compatibility; the Ascend kernels
            manage the dropout mask generation internally, so the value does not change the behavior. Default:
            ``True``.
        sync (bool, optional): Reserved flag for torch_npu signature compatibility; the value does not change the
            behavior. Default: ``False``.
        softmax_layout (str, optional): Layout of the softmax statistics. Only ``""`` and ``"TND"`` are supported, and
            ``"TND"`` requires `input_layout` to be ``"TND"``. Default: ``""``.
        sink (Tensor, optional): Attention sink of shape :math:`(N,)` used for the streaming softmax. Default:
            ``None``.
        dropout_mask (Tensor, optional): Dropout mask to use instead of generating one from `seed` and `offset`.
            Default: ``None``.
        seed (int, optional): Seed used to generate the dropout mask. It is only honoured when `dropout_mask` is
            provided. Default: ``0``.
        offset (int, optional): Offset used to generate the dropout mask. It is only honoured when `dropout_mask` is
            provided. Default: ``0``.

    Returns:
        tuple, a tuple containing:

        - **attention_out** (Tensor) - The attention output, with the same dtype as `query`. Its shape is
          :math:`(B, S_0, H)` / :math:`(S_0, B, H)` for the ``BSH`` / ``SBH`` layouts, :math:`(B, N, S_0, D)` /
          :math:`(B, S_0, N, D)` for the ``BNSD`` / ``BSND`` layouts and :math:`(T, N, D)` for the ``TND`` layout.
        - **softmax_max** (Tensor) - The row-wise maximum of the attention scores, with dtype float32.
        - **softmax_sum** (Tensor) - The row-wise sum of the exponentiated attention scores, with dtype float32.
        - **softmax_out** (Tensor) - An empty auxiliary tensor with the same dtype as `query`.
        - **seed** (int) - The seed used to generate the dropout mask.
        - **offset** (int) - The offset used to generate the dropout mask.
        - **numels** (int) - The number of elements of the dropout mask. It is always computed from the shapes, also when
          `dropout_mask` is provided (torch_npu leaves it uninitialized in that case).

    Raises:
        TypeError: If `query`, `key` or `value` is not a Tensor.
        ValueError: If the dtype of `query`, `key` or `value` is not float16, float32 or bfloat16.
        ValueError: If the dtype of `atten_mask` is neither bool nor uint8.
        ValueError: If the rank of `query`, `key` or `value` is neither 3 nor 4, or is not 4 for the ``BNSD`` and
            ``BSND`` layouts.
        ValueError: If `head_num` is not greater than 0.
        ValueError: If `keep_prob` is not in range :math:`(0, 1]`.
        ValueError: If `input_layout` is not one of ``BSH``, ``SBH``, ``BNSD``, ``BSND`` and ``TND``.
        ValueError: If `softmax_layout` is neither ``""`` nor ``"TND"``, or `softmax_layout` is ``"TND"`` while
            `input_layout` is not ``"TND"``.
        ValueError: If `sparse_mode` is out of range for the given `input_layout`.
        ValueError: If `actual_seq_qlen` or `actual_seq_kvlen` is ``None`` while `input_layout` is ``"TND"``.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import numpy as np
        >>> from mindspore import Tensor, mint
        >>> ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
        >>> query = Tensor(np.ones((2, 2, 8, 8)), ms.float16)
        >>> key = Tensor(np.ones((2, 2, 8, 8)), ms.float16)
        >>> value = Tensor(np.ones((2, 2, 8, 8)), ms.float16)
        >>> attention_out, softmax_max, softmax_sum, softmax_out, seed, offset, numels = \
        ...     mint.npu.npu_fusion_attention(query, key, value, 2, "BNSD", scale=0.125)
        >>> print(attention_out.shape, attention_out.dtype)
        (2, 2, 8, 8) Float16
        >>> print(softmax_max.shape, softmax_sum.shape, softmax_out.shape)
        (2, 2, 8, 8) (2, 2, 8, 8) (0,)
