mindspore.mint._foreach_norm
===========================

.. py:function:: mindspore.mint._foreach_norm(self, ord=2, dtype=None)

    计算非空列表或元组中每个张量的向量范数，对每个张量的所有维度归约为标量。

    .. note::
        该接口支持Ascend平台的PyNative模式。

    参数：
        - **self** (Union[tuple[Tensor], list[Tensor]]) - 输入张量序列，支持float16、float32和bfloat16。各张量的形状可以不同。
        - **ord** (Union[int, float]，可选) - 范数阶数，支持零、正负有限阶数及正负无穷。默认值： ``2`` 。
        - **dtype** (:class:`mindspore.dtype`，可选) - 计算及输出的数据类型。指定时，每个输入必须能够无精度收窄地转换为该类型。支持float16、float32和bfloat16。为 ``None`` 时，各输出沿用对应输入的数据类型。默认值： ``None`` 。

    返回：
        tuple[Tensor]，按输入顺序返回每个输入对应的零维张量。

    异常：
        - **TypeError** - `self` 不是张量列表或元组，或 `ord` 不是数值。
        - **RuntimeError** - `self` 为空、输入数据类型不支持，或 `dtype` 会造成输入类型收窄。
        - **RuntimeError** - `ord` 为布尔值或复数。

    支持平台：
        ``Ascend``

    样例：

    .. code-block:: python

        import mindspore as ms
        from mindspore import Tensor, mint
        ms.set_context(mode=ms.PYNATIVE_MODE)
        values = [Tensor([3., 4.], ms.float32), Tensor([5., 12.], ms.float32)]
        output = mint._foreach_norm(values)
        print([item.asnumpy().item() for item in output])
        # [5.0, 13.0]
