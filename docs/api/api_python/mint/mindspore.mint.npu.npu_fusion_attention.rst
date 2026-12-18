mindspore.mint.npu.npu_fusion_attention
=======================================

.. py:function:: mindspore.mint.npu.npu_fusion_attention(query, key, value, head_num, input_layout, pse=None, padding_mask=None, atten_mask=None, scale=1.0, keep_prob=1.0, pre_tockens=2147483647, next_tockens=2147483647, inner_precise=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False, softmax_layout="", sink=None, dropout_mask=None, seed=0, offset=0)

    融合的多头注意力计算，将缩放点积、可选的注意力掩码、可选的 dropout 以及 softmax 归一化合并到单个算子中，
    同时返回反向计算所需的辅助张量与 dropout 随机状态。

    .. math::
        attention = \operatorname{softmax}(query \cdot key^T \cdot scale) \cdot value

    .. note::
        仅支持 Ascend PyNative 模式。支持 `query` 、 `key` 、 `value` 、 `pse` 和 `sink` 的一阶反向，
        不支持高阶反向。仅 `attention_out` 可求导，其余输出为辅助张量。不支持 float64 输入。
        在 Ascend 950 芯片上暂不支持 `sink` 参数，该参数会被忽略，此行为与 torch_npu 一致。
        在 Ascend 950 芯片上反向内核不计算 `pse` 的梯度，返回的 `pse` 梯度为未计算缓冲区，此行为与同芯片的
        torch_npu 一致。
        `gen_mask_parallel` 与 `sync` 为兼容 torch_npu 签名的保留参数；Ascend 内核内部管理 dropout 掩码生成，
        两个取值不改变行为。

    参数：
        - **query** (Tensor) - 查询张量。3 维时 shape 为 :math:`(B, S_0, H)` 或 :math:`(S_0, B, H)`，
          4 维时 shape 为 :math:`(B, N, S_0, D)` 或 :math:`(B, S_0, N, D)`。
          数据类型支持 float16、bfloat16 和 float32。
        - **key** (Tensor) - 键张量，数据类型与 `query` 相同，shape 由 `input_layout` 决定。
        - **value** (Tensor) - 值张量，数据类型与 `query` 相同，shape 由 `input_layout` 决定。
        - **head_num** (int) - 注意力头数，必须大于 0。
        - **input_layout** (str) - `query` 、 `key` 和 `value` 的布局，大小写不敏感，
          取值必须为 ``BSH`` 、 ``SBH`` 、 ``BNSD`` 、 ``BSND`` 或 ``TND``。
        - **pse** (Tensor，可选) - 先与注意力分数 :math:`query \cdot key^T` 相加、再一同缩放的位置编码，
          即分数为 :math:`(query \cdot key^T + pse) \cdot scale`，shape 支持
          :math:`(B, N, S_0, S_1)` 和 :math:`(1, N, S_0, S_1)`。默认值： ``None`` 。
        - **padding_mask** (Tensor，可选) - 标记 padding 位置的掩码，数据类型为 bool 或 uint8，
          与 `atten_mask` 一起原样传递给融合算子。默认值： ``None`` 。
        - **atten_mask** (Tensor，可选) - 注意力掩码，数据类型为 bool 或 uint8。默认值： ``None`` 。
        - **scale** (float，可选) - 作用在注意力分数上的缩放系数。默认值： ``1.0`` 。
        - **keep_prob** (float，可选) - dropout 的保留概率，取值范围为 :math:`(0, 1]`，
          取 ``1.0`` 时不做 dropout。默认值： ``1.0`` 。
        - **pre_tockens** (int，可选) - 当前 token 左侧的 token 数量。默认值： ``2147483647`` 。
        - **next_tockens** (int，可选) - 当前 token 右侧的 token 数量。默认值： ``2147483647`` 。
        - **inner_precise** (int，可选) - 内部计算的精度模式。默认值： ``0`` 。
        - **prefix** (list[int]，可选) - prefix 稀疏模式使用的前缀序列长度。默认值： ``None`` 。
        - **actual_seq_qlen** (list[int]，可选) - `query` 的累积序列长度， ``TND`` 布局时必填。
          默认值： ``None`` 。
        - **actual_seq_kvlen** (list[int]，可选) - `key` 和 `value` 的累积序列长度， ``TND`` 布局时必填。
          默认值： ``None`` 。
        - **sparse_mode** (int，可选) - 注意力掩码的稀疏模式。默认值： ``0`` 。
        - **gen_mask_parallel** (bool，可选) - 兼容 torch_npu 签名的保留参数；Ascend 内核内部管理 dropout 掩码
          生成，该取值不改变行为。默认值： ``True`` 。
        - **sync** (bool，可选) - 兼容 torch_npu 签名的保留参数，该取值不改变行为。默认值： ``False`` 。
        - **softmax_layout** (str，可选) - softmax 统计量的布局。仅支持 ``""`` 和 ``"TND"``，
          且 ``"TND"`` 要求 `input_layout` 为 ``"TND"``。默认值： ``""`` 。
        - **sink** (Tensor，可选) - shape 为 :math:`(N,)` 的 attention sink，用于流式 softmax。
          默认值： ``None`` 。
        - **dropout_mask** (Tensor，可选) - 直接使用的 dropout 掩码，不再根据 `seed` 和 `offset` 生成。
          默认值： ``None`` 。
        - **seed** (int，可选) - 生成 dropout 掩码使用的种子，仅在提供 `dropout_mask` 时生效。默认值： ``0`` 。
        - **offset** (int，可选) - 生成 dropout 掩码使用的偏移，仅在提供 `dropout_mask` 时生效。默认值： ``0`` 。

    返回：
        tuple，包含以下内容：

        - **attention_out** (Tensor) - 注意力输出，数据类型与 `query` 相同。 ``BSH`` / ``SBH`` 布局时 shape 为
          :math:`(B, S_0, H)` / :math:`(S_0, B, H)`， ``BNSD`` / ``BSND`` 布局时 shape 为
          :math:`(B, N, S_0, D)` / :math:`(B, S_0, N, D)`， ``TND`` 布局时 shape 为 :math:`(T, N, D)`。
        - **softmax_max** (Tensor) - 注意力分数逐行最大值，数据类型为 float32。
        - **softmax_sum** (Tensor) - 注意力分数逐行指数和，数据类型为 float32。
        - **softmax_out** (Tensor) - 空辅助张量，数据类型与 `query` 相同。
        - **seed** (int) - 生成 dropout 掩码使用的种子。
        - **offset** (int) - 生成 dropout 掩码使用的偏移。
        - **numels** (int) - dropout 掩码的元素个数。即使提供了 `dropout_mask` 也按 shape 计算
          （torch_npu 在该场景返回未初始化值）。

    异常：
        - **TypeError** - `query` 、 `key` 或 `value` 不是 Tensor。
        - **ValueError** - `query` 、 `key` 或 `value` 的数据类型不是 float16、float32 或 bfloat16。
        - **ValueError** - `atten_mask` 的数据类型既不是 bool 也不是 uint8。
        - **ValueError** - `query` 、 `key` 或 `value` 的维度不是 3 或 4，或 `input_layout` 为
          ``BNSD`` 或 ``BSND`` 时维度不是 4。
        - **ValueError** - `head_num` 不大于 0。
        - **ValueError** - `keep_prob` 不在 :math:`(0, 1]` 范围内。
        - **ValueError** - `input_layout` 不是 ``BSH`` 、 ``SBH`` 、 ``BNSD`` 、 ``BSND`` 或 ``TND``。
        - **ValueError** - `softmax_layout` 不是 ``""`` 或 ``"TND"``，或 `softmax_layout` 为 ``"TND"`` 而
          `input_layout` 不是 ``"TND"``。
        - **ValueError** - 给定 `input_layout` 下 `sparse_mode` 超出范围。
        - **ValueError** - `input_layout` 为 ``"TND"`` 时 `actual_seq_qlen` 或 `actual_seq_kvlen` 为 ``None``。

    支持平台：
        ``Ascend``

    样例：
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
