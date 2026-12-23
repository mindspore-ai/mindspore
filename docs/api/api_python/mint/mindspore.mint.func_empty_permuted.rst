mindspore.mint.empty_permuted
=============================

.. py:function:: mindspore.mint.empty_permuted(size, physical_layout, *, dtype=None, device=None, pin_memory=False)

    创建具有指定物理维度顺序的未初始化 Tensor，逻辑形状为 `size`。
    `physical_layout` 从物理最外层到最内层依次列出逻辑维度索引。例如，四维张量的
    ``(0, 2, 3, 1)`` 表示通道维位于物理最内层。输出是新分配存储的视图，步长与指定顺序一致，初始元素值不确定。

    .. note::
        本接口支持 PyNative 模式。

    参数：
        - **size** (Union[tuple[int], list[int]]) - 输出的逻辑形状，各维大小必须非负。
        - **physical_layout** (Union[tuple[int], list[int]]) - ``range(len(size))`` 的一个排列，不支持负维度索引。

    关键字参数：
        - **dtype** (:class:`mindspore.dtype`, 可选) - 输出类型，支持 bool、uint8、int8、int16、int32、int64、float16、bfloat16、float32、float64、complex64 和 complex128。为 ``None`` 时使用 float32。默认值： ``None``。
        - **device** (str, 可选) - 分配设备，支持 ``"Ascend"``、``"npu"``、``"CPU"``、``"cpu"`` 和 ``"meta"``。为 ``None`` 时使用当前设备。默认值： ``None``。
        - **pin_memory** (Union[bool, None], 可选) - 是否分配锁页 CPU 内存。分配真实存储时，``True`` 要求 CPU 设备；Meta Tensor 仅含元信息、不分配物理存储并忽略此选项。``None`` 等价于 ``False``。默认值： ``False``。

    返回：
        Tensor，形状为 `size`，具有指定的数据类型、设备以及由 `physical_layout` 决定的步长。

    异常：
        - **TypeError** - `size` 或 `physical_layout` 不是整数元组或列表，或者 `pin_memory` 既不是 bool 也不是 ``None``。
        - **ValueError** - `size` 含负值。
        - **RuntimeError** - `physical_layout` 不是 ``range(len(size))`` 的排列，或者为 Ascend 设备请求锁页内存。
