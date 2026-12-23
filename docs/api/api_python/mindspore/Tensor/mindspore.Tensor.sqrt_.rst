mindspore.Tensor.sqrt\_
=======================

.. py:method:: mindspore.Tensor.sqrt_() -> Tensor

    逐元素计算此Tensor的平方根，并原地更新此Tensor。

    返回此Tensor本身，shape和dtype保持不变。此Tensor的别名可观察到更新后的值。

    支持的数据类型为float16、float32、float64、bfloat16、complex64和complex128。
    不支持整数和布尔类型。负实数的结果为NaN，复数取主平方根。

    .. note::
        此方法支持Ascend平台的PyNative模式。

    返回：
        Tensor，原地更新后的此Tensor。

    支持平台：
        ``Ascend``
