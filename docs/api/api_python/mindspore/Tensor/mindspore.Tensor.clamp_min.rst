mindspore.Tensor.clamp_min
=========================

.. py:method:: mindspore.Tensor.clamp_min(min) -> Tensor

    将Tensor的每个元素限制为不小于给定下界。

    当 ``self >= min`` 时返回原元素，否则返回下界。Tensor下界与当前Tensor进行广播，NaN值传播至输出。该操作不修改输入。

    .. note::
        支持Ascend上的PyNative模式。当前Tensor支持uint8、int8、int16、int32、int64、float16、bfloat16、float32和float64，当前Tensor不支持bool和复数类型。对于上述支持的当前Tensor类型，下界Tensor可以为bool类型。
        元素等于下界时，梯度传递给当前Tensor，不传递给下界。

    参数：
        - **min** (Union[Tensor, number]) - 必填下界。Tensor下界必须与当前Tensor可广播；标量下界可以是int、float或bool。

    返回：
        Tensor。Tensor下界对应的输出shape为广播后的shape，标量下界对应的输出shape与当前Tensor相同。
        输出数据类型遵循类型提升规则。例如，整数Tensor与浮点标量下界产生float32输出；float16 Tensor与标量下界产生float16输出。

    异常：
        - **TypeError** - 未提供 `min` ，或 `min` 为None，或既不是Tensor也不是支持的标量。
        - **RuntimeError** - 输入shape无法广播。

    支持平台：
        ``Ascend``

    样例：
        >>> import mindspore as ms
        >>> from mindspore import Tensor
        >>> x = Tensor([-2., 0., 2.], ms.float32)
        >>> print(x.clamp_min(min=0.5))
        [0.5 0.5 2. ]
        >>> lower = Tensor([[0.], [1.]], ms.float32)
        >>> print(x.clamp_min(lower))
        [[0. 0. 2.]
         [1. 1. 2.]]
