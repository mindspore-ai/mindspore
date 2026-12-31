mindspore.mint.npu.npu_fusion_attention_grad
=============================================

.. py:function:: mindspore.mint.npu.npu_fusion_attention_grad(query, key, value, dy, head_num, input_layout, *, pse=None, padding_mask=None, atten_mask=None, softmax_max=None, softmax_sum=None, softmax_in=None, attention_in=None, scale_value=1.0, keep_prob=1.0, pre_tockens=2147483647, next_tockens=2147483647, inner_precise=0, seed=0, offset=0, numels=0, prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False, softmax_layout="", sink=None)

    计算融合注意力 :func:`mindspore.mint.npu.npu_fusion_attention` 的一阶梯度，返回 `query`、`key`、`value`、`pse` 和 `sink` 的梯度。
    本接口与 ``torch_npu.npu_fusion_attention_grad`` 的参数和返回契约一致。

    .. note::
        仅支持 Ascend PyNative 模式。该算子本身为一阶梯度辅助接口，不支持高阶反向。
        当 `pse` 为 ``None`` 时，`dpse` 返回 ``None``；当 `sink` 为 ``None`` 时，`dsink` 返回长度为 0 的 float32 Tensor。
        当 `keep_prob` 小于 1 时，需要传入前向返回的 `seed`、`offset` 和 `numels`。
        在 Ascend 950 芯片上，`pse` 的梯度为未计算缓冲区，此行为与 torch_npu 一致。

    参数：
        - **query** (Tensor) - 查询张量，3 维或 4 维，数据类型支持 float16、bfloat16 和 float32。
        - **key** (Tensor) - 键张量，数据类型与 `query` 相同，shape 由 `input_layout` 决定。
        - **value** (Tensor) - 值张量，数据类型与 `query` 相同，shape 由 `input_layout` 决定。
        - **dy** (Tensor) - 注意力输出的梯度，shape 与 `query` 相同。
        - **head_num** (int) - 注意力头数，必须大于 0。
        - **input_layout** (str) - `query`、`key` 和 `value` 的布局，大小写不敏感，取值必须为 ``BSH``、``SBH``、``BNSD``、``BSND`` 或 ``TND``。
        - **pse** (Tensor，可选) - 位置编码输入，shape 支持 :math:`(B, N, S_0, S_1)` 和 :math:`(1, N, S_0, S_1)`。默认值： ``None``。
        - **padding_mask** (Tensor，可选) - padding 掩码，数据类型为 bool 或 uint8。默认值： ``None``。
        - **atten_mask** (Tensor，可选) - 注意力掩码，数据类型为 bool 或 uint8。默认值： ``None``。
        - **softmax_max** (Tensor，可选) - 前向返回的注意力分数逐行最大值。默认值： ``None``。
        - **softmax_sum** (Tensor，可选) - 前向返回的注意力分数逐行指数和。默认值： ``None``。
        - **softmax_in** (Tensor，可选) - 可选的 softmax 统计量。默认值： ``None``。
        - **attention_in** (Tensor，可选) - 前向返回的注意力输出。默认值： ``None``。
        - **scale_value** (float，可选) - 作用在注意力分数上的缩放系数。默认值： ``1.0``。
        - **keep_prob** (float，可选) - dropout 的保留概率，取值范围为 :math:`(0, 1]`。默认值： ``1.0``。
        - **pre_tockens** (int，可选) - 当前 token 左侧的 token 数量。默认值： ``2147483647``。
        - **next_tockens** (int，可选) - 当前 token 右侧的 token 数量。默认值： ``2147483647``。
        - **inner_precise** (int，可选) - 内部计算的精度模式。默认值： ``0``。
        - **seed** (int，可选) - 前向返回的 dropout 种子。默认值： ``0``。
        - **offset** (int，可选) - 前向返回的 dropout 偏移。默认值： ``0``。
        - **numels** (int，可选) - 前向返回的 dropout 掩码元素个数。默认值： ``0``。
        - **prefix** (list[int]，可选) - prefix 稀疏模式使用的前缀序列长度。默认值： ``None``。
        - **actual_seq_qlen** (list[int]，可选) - `query` 的累积序列长度， ``TND`` 布局时必填。默认值： ``None``。
        - **actual_seq_kvlen** (list[int]，可选) - `key` 和 `value` 的累积序列长度， ``TND`` 布局时必填。默认值： ``None``。
        - **sparse_mode** (int，可选) - 注意力掩码的稀疏模式。默认值： ``0``。
        - **gen_mask_parallel** (bool，可选) - 兼容 torch_npu 签名的保留参数。默认值： ``True``。
        - **sync** (bool，可选) - 兼容 torch_npu 签名的保留参数。默认值： ``False``。
        - **softmax_layout** (str，可选) - softmax 统计量的布局，仅支持 ``""`` 和 ``"TND"``。默认值： ``""``。
        - **sink** (Tensor，可选) - shape 为 :math:`(N,)` 的 attention sink。默认值： ``None``。

    返回：
        tuple，包含以下内容：

        - **dquery** (Tensor) - `query` 的梯度，shape 和数据类型与 `query` 相同。
        - **dkey** (Tensor) - `key` 的梯度，shape 和数据类型与 `key` 相同。
        - **dvalue** (Tensor) - `value` 的梯度，shape 和数据类型与 `value` 相同。
        - **dpse** (Tensor) - `pse` 的梯度，shape 和数据类型与 `pse` 相同；当 `pse` 为 ``None`` 时为 ``None``。
        - **dsink** (Tensor) - `sink` 的梯度；当 `sink` 为 ``None`` 时为长度为 0 的 float32 Tensor。

    异常：
        - **ValueError** - `query`、`key`、`value` 或 `dy` 的维度不是 3 或 4，或数据类型不受支持。
        - **ValueError** - `head_num` 不大于 0，`keep_prob` 不在 :math:`(0, 1]` 范围内，`input_layout` 不受支持，或给定布局下 `sparse_mode` 超出范围。
        - **ValueError** - `input_layout` 为 ``"TND"`` 时 `actual_seq_qlen` 或 `actual_seq_kvlen` 为 ``None``。

    支持平台：
        ``Ascend``

    样例：
        >>> import numpy as np
        >>> import mindspore as ms
        >>> from mindspore import Tensor, mint
        >>> ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
        >>> query = Tensor(np.ones((1, 2, 8, 8)), ms.float16)
        >>> key = Tensor(np.ones((1, 2, 8, 8)), ms.float16)
        >>> value = Tensor(np.ones((1, 2, 8, 8)), ms.float16)
        >>> dy = Tensor(np.ones((1, 2, 8, 8)), ms.float16)
        >>> attention_out, softmax_max, softmax_sum, _, _, _, _ = \
        ...     mint.npu.npu_fusion_attention(query, key, value, 2, "BNSD", scale=0.125)
        >>> dq, dk, dv, dpse, dsink = mint.npu.npu_fusion_attention_grad(
        ...     query, key, value, dy, 2, "BNSD", softmax_max=softmax_max, softmax_sum=softmax_sum,
        ...     attention_in=attention_out, scale_value=0.125)
        >>> print(dq.shape, dq.dtype)
        (1, 2, 8, 8) Float16
