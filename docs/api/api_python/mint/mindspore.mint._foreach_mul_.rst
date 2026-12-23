mindspore.mint._foreach_mul_
===========================

.. py:function:: mindspore.mint._foreach_mul_(self, scalar)

    对非空张量列表或元组中的每个张量执行原地乘法。乘数支持共享标量、逐项标量序列、逐项张量序列或共享零维张量四种重载。

    .. note::
        该接口支持Ascend平台的PyNative模式，返回包含原始已修改张量的原始列表或元组。
        原地运算不能改变目标张量的形状或数据类型。所有重载均不接受 ``alpha`` 参数。

    参数：
        - **self** (Union[list[Tensor], tuple[Tensor]]) - 非空张量序列，支持的数据类型包括float16、float32、bfloat16和int32。
        - **scalar** (Union[int, float, bool]) - 每个输入张量共享的乘数。
        - **scalars** (Union[list[number], tuple[number]]) - ``scalar`` 的另一种重载，每个输入对应一个乘数，序列长度必须与 ``self`` 相同。
        - **other** (Union[list[Tensor], tuple[Tensor], Tensor]) - ``scalar`` 的另一种重载，为等长张量序列或共享零维张量。每一项可以广播到对应目标张量，且不能改变目标形状。

    返回：
        Union[list[Tensor], tuple[Tensor]]，原始 ``self`` 容器。

    异常：
        - **TypeError** - 参数不匹配任何重载。
        - **RuntimeError** - 序列为空、序列长度不同，或单个张量 ``other`` 不是零维。
        - **RuntimeError** - 原地运算的形状、类型或梯度使用不合法。

    支持平台：
        ``Ascend``

    样例：

    .. code-block:: python

        import mindspore as ms
        from mindspore import Tensor, mint
        ms.set_context(mode=ms.PYNATIVE_MODE)
        values = [Tensor([1., 2.], ms.float32)]
        output = mint._foreach_mul_(values, scalar=2.)
        print(output is values)
        # True
        print(values[0].asnumpy())
        # [2. 4.]
