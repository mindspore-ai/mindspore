mindspore.Tensor.random\_
=======================================

.. py:method:: mindspore.Tensor.random_(from=0, to=None, *, generator=None)

    按数据类型决定的默认范围生成离散均匀分布随机整数，原地更新输入Tensor。
    浮点Tensor中生成的数值也为整数值，输出的shape和dtype不变。

    指定边界时，采样区间为 :math:`[from, to)`。

    .. note::
        只传入一个位置参数时，该参数表示上界，例如 ``input.random_(10)`` 的采样区间为 :math:`[0, 10)`。
        显式传入下界时，需同时提供 `to`，其值可以为 ``None``。
        `from` 是Python保留字，按关键字传入时可使用 ``**{"from": 3, "to": None}``。

    参数：
        - **from** (int，可选) - 采样区间的下界。默认值： ``0``。
        - **to** (Union[int, None]，可选) - 不包含在采样区间内的上界。
          为 ``None`` 时，根据输入dtype确定采样上界。默认值： ``None``。

    关键字参数：
        - **generator** (:class:`mindspore.Generator`，可选) - 伪随机数生成器。
          默认值： ``None``，使用执行设备的默认生成器。

    返回：
        原地更新后的输入Tensor，shape和dtype不变。

    异常：
        - **TypeError** - 参数类型或参数组合不合法。
        - **RuntimeError** - 下界大于等于上界，或边界超出dtype允许的范围。
