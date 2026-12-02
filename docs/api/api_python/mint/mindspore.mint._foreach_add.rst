mindspore.mint._foreach_add
=========================

.. py:function:: mindspore.mint._foreach_add(self, scalar)
                 mindspore.mint._foreach_add(self, scalars)
                 mindspore.mint._foreach_add(self, other, *, alpha=1)

    将标量、标量序列、张量序列或零维张量与 `self` 中的每个张量相加，返回新张量组成的元组。输入张量保持原值。

    `other` 重载计算 :math:`output_i = self_i + alpha * other_i`。当 `other` 为单个张量时，必须为零维张量，供所有输入共用。标量和标量序列重载不接受 `alpha`。

    .. note::
        该接口支持 Ascend PyNative 模式。张量序列中对应元素支持广播，输出类型遵循张量和标量的类型提升规则。
        通过 `scalar` 或 `scalars` 传入的复数与 float32、bfloat16、bool 或 int32 输入组合时，输出为 complex64；与 float64 输入组合时，输出为 complex128。
        float16 输入与复数 `scalar` 或 `scalars` 组合需要尚不支持的 complex32 类型。实数张量输入不支持复数 `alpha`。

    参数：
        - **self** (Union[list[Tensor], tuple[Tensor]]) - 非空张量序列。支持的类型包括 float16、float32、bfloat16 和 int32。
        - **scalar** (Union[int, float, bool, complex]) - 与每个输入张量相加的标量。
        - **scalars** (Union[list[number], tuple[number]]) - `scalar` 的替代参数，每个输入对应一个标量，序列长度须与 `self` 一致。
        - **other** (Union[list[Tensor], tuple[Tensor], Tensor]) - `scalar` 的替代参数，为与 `self` 等长的张量序列或一个零维张量。

    关键字参数：
        - **alpha** (Union[int, float, bool, complex], 可选) - `other` 的乘数，仅用于张量及张量序列重载。默认值： ``1`` 。

    返回：
        tuple[Tensor, ...]，每个输入对应一个新张量。

    异常：
        - **TypeError** - 参数不能匹配任一重载。
        - **TypeError** - float16 输入与复数 `scalar` 或 `scalars` 组合。
        - **RuntimeError** - 输入序列为空、序列长度不一致，或单张量 `other` 不是零维。
        - **RuntimeError** - 不支持输入类型、广播形状或 `alpha`。

    支持平台：
        ``Ascend``

    样例：
        >>> import mindspore as ms
        >>> from mindspore import Tensor, mint
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> values = [Tensor([1., 2.], ms.float32)]
        >>> output = mint._foreach_add(values, scalar=2.)
        >>> print(output[0].asnumpy())
        [3. 4.]
        >>> print(values[0].asnumpy())
        [1. 2.]
