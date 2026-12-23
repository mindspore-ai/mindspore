mindspore.mint.empty_strided
===========================

.. py:function:: mindspore.mint.empty_strided(size, stride, *, dtype=None, device=None, pin_memory=False)

    创建具有指定形状和步长的未初始化Tensor，返回值的内容未定义。

    .. versionadded:: 3.0

    若任一维度为零，存储元素数为零；否则为 :math:`1 + \sum_i (size_i - 1) \times stride_i`。
    允许重叠布局，但在重叠元素上执行操作的行为未定义。

    .. note::
        仅支持PyNative模式。拒绝负步长。逻辑元素数、形状各前缀乘积和以字节为单位的存储大小须在有符号64位整数范围内。
        目标PTA版本可能为负步长或溢出的请求分配不足的存储，本接口会在分配前拒绝此类请求。
        `device` 为 ``None`` 时使用当前MindSpore设备。不支持设备对象或带设备索引的字符串。

    参数：
        - **size** (Union[tuple[int], list[int]]) - 输出形状，各项非负。
        - **stride** (Union[tuple[int], list[int]]) - 以元素为单位的步长，各项非负，长度须与 `size` 相同。

    关键字参数：
        - **dtype** (:class:`mindspore.dtype`，可选) - 输出的定宽数值或布尔数据类型。默认 ``None``，使用 :class:`mindspore.float32`。
        - **device** (str，可选) - 输出设备，支持 ``"Ascend"``、 ``"npu"``、 ``"CPU"``、 ``"cpu"`` 和 ``"meta"``。默认 ``None``。
        - **pin_memory** (Union[bool, None]，可选) - 是否分配锁页主机内存，仅输出设备为CPU时生效。``None`` 等价于 ``False``，Meta Tensor不分配存储并忽略此参数。默认 ``False``。

    返回：
        Tensor，具有指定的形状、步长、数据类型和设备。

    异常：
        - **TypeError** - `size` 或 `stride` 不是整数tuple或list，或 `dtype` 不是定宽数值或布尔类型。
        - **ValueError** - 长度不一致、存在负数或存储大小溢出。
        - **RuntimeError** - `pin_memory` 为 ``True``，但输出设备既不是CPU也不是Meta。

    支持平台：
        ``Ascend`` ``CPU``
