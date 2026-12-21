mindspore.mint.rsub
==================

.. py:function:: mindspore.mint.rsub(input, other, *, alpha=1) -> Tensor

    逐元素从 `other` 中减去缩放后的 `input`，计算 :math:`other - alpha \times input`。
    支持广播和类型提升。`other` 为浮点数时，整数输入提升为float32，浮点输入保持原类型；
    `other` 为Tensor时遵循Tensor类型提升规则。

    .. note::
        支持Ascend PyNative模式。不支持布尔类型Tensor输入和 ``torch.rsub`` 的 `out` 参数。
        float16输入与复数标量 `other` 组合会产生complex32结果，当前不支持。
        Tensor重载中，非零维float16 Tensor与零维复数Tensor组合也需要complex32，当前不支持。
        零维复数Tensor位于CPU或Ascend时均受此限制。
        当 `other` 为数值时，`alpha` 也可作为第三个位置参数传入。

    参数：
        - **input** (Tensor) - 输入Tensor。支持uint8、int8、int16、int32、int64、float16、
          bfloat16、float32、float64、complex64和complex128。
        - **other** (Union[Tensor, number]) - 被减数。Tensor的shape必须能与 `input` 广播。

    关键字参数：
        - **alpha** (number，可选) - `input` 的缩放因子，默认值为 ``1``。
          当 `other` 为Tensor时，必须通过关键字传入。

    返回：
        Tensor，shape为广播后的shape，数据类型为提升后的类型。

    异常：
        - **TypeError** - `input` 不是Tensor，或 `other` 不是Tensor或数值。
        - **TypeError** - 结果需要complex32类型。
        - **RuntimeError** - 请求尚未接入的标准图模式推导。
