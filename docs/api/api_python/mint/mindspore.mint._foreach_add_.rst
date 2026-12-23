mindspore.mint._foreach_add_
===========================

.. py:function:: mindspore.mint._foreach_add_(self, scalar)

    对非空张量列表或元组中的每个张量执行原地加法。支持标量、逐项标量序列、逐项张量序列，以及共享的零维张量四种重载。

    使用 ``other`` 的张量和张量序列重载接受仅限关键字的 ``alpha`` 参数，计算 :math:`self_i = self_i + alpha * other_i`。
    单个张量 ``other`` 必须是零维张量。标量和标量序列重载不接受 ``alpha``。

    .. note::
        该接口支持Ascend平台的PyNative模式，返回包含原始已修改张量的原始列表或元组。

    参数：
        - **self** (Union[list[Tensor], tuple[Tensor]]) - 非空输入张量序列，支持的数据类型包括float16、float32、bfloat16和int32。
        - **scalar** (Union[int, float, bool]) - 加到每个输入张量上的标量。
        - **scalars** (Union[list[number], tuple[number]]) - ``scalar`` 的另一种重载，为每个输入提供一个标量，长度必须与 ``self`` 相同。
        - **other** (Union[list[Tensor], tuple[Tensor], Tensor]) - ``scalar`` 的另一种重载，为等长张量序列或共享的零维张量。张量序列的每一项可广播到对应目标张量，且不能改变目标形状。

    关键字参数：
        - **alpha** (Union[int, float, bool]，可选) - ``other`` 的乘数，仅张量和张量序列重载支持。默认值： ``1`` 。

    返回：
        Union[list[Tensor], tuple[Tensor]]，原始 ``self`` 容器。

    异常：
        - **TypeError** - 参数不匹配任何重载。
        - **RuntimeError** - ``self`` 为空、序列长度不同，或单个张量 ``other`` 不是零维。
        - **RuntimeError** - 原地运算的形状、类型或梯度使用不合法。

    支持平台：
        ``Ascend``

    样例：

    .. code-block:: python

        import mindspore as ms
        from mindspore import Tensor, mint
        ms.set_context(mode=ms.PYNATIVE_MODE)
        values = [Tensor([1., 2.], ms.float32)]
        output = mint._foreach_add_(values, scalar=2.)
        print(output is values)
        # True
        print(values[0].asnumpy())
        # [3. 4.]
