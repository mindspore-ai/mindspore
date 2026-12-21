mindspore.mint.as_strided
========================

.. py:function:: mindspore.mint.as_strided(input, size, stride, storage_offset=None)

    按指定的形状、步长和存储偏移创建 `input` 的视图，与输入共享底层存储。步长和偏移以元素为单位。
    输入为视图时，边界检查仍以底层存储为准。空视图不访问存储；重叠视图上的原地操作行为未定义。

    .. warning::
        仅支持Ascend上的PyNative模式。

    参数：
        - **input** (Tensor) - 输入Tensor。支持bool、uint8、int8、int16、int32、int64、float16、bfloat16、float32、float64、complex64和complex128。
        - **size** (Union[tuple[int], list[int]]) - 输出的非负维度。
        - **stride** (Union[tuple[int], list[int]]) - 非负步长，长度须与 `size` 相同。
        - **storage_offset** (int, 可选) - 底层存储中的非负绝对偏移。为 ``None`` 时继承输入的偏移。默认值： ``None`` 。

    返回：
        Tensor，形状为 `size` 、数据类型与 `input` 相同的视图。

    异常：
        - **TypeError** - 参数类型错误。
        - **RuntimeError** - 形状与步长长度不同，维度、步长或偏移为负，视图越过存储边界，或存储大小计算溢出。
