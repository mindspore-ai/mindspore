mindspore.mint._foreach_lerp
============================

.. py:function:: mindspore.mint._foreach_lerp(input, tensors1, weight) -> tuple[Tensor]

    对两个张量列表中的每对张量逐元素进行线性插值。

    对于列表中的第 :math:`i` 个元素，按如下公式计算：

    .. math::
        out_i = input_i + weight * (tensors1_i - input_i)

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **input** (tuple[Tensor]) - 线性插值的起始张量列表。
        - **tensors1** (tuple[Tensor]) - 线性插值的终止张量列表，长度必须与 `input` 一致。
          其对应元素的数据类型必须与 `input` 一致，支持 float16、float32 或 bfloat16。
        - **weight** (Union[float, tuple[Tensor]]) - 插值权重。为标量时对所有元素生效；
          为张量列表时长度必须与 `input` 一致，且对应元素数据类型必须与 `input` 一致。

    返回：
        tuple[Tensor]，与 `input` 长度相同、逐元素计算得到的插值结果。

    异常：
        - **TypeError** - 如果 `input` 或 `tensors1` 不是张量组成的 tuple 或 list。
        - **ValueError** - 如果 `input`、`tensors1`、`weight` 的长度不一致。
        - **TypeError** - 如果对应张量数据类型不一致，或不属于 float16、float32、bfloat16。

.. seealso::
    :func:`mindspore.mint._foreach_lerp_` 为原地更新版本。
