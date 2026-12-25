mindspore.Tensor.from_numpy
===========================

.. py:method:: mindspore.Tensor.from_numpy(array)
    :staticmethod:

    创建与NumPy数组共享存储的CPU张量，保留数组按元素计的步长。
    支持的布局和字节序见 :func:`mindspore.from_numpy` 。

    .. warning::
        该接口已废弃，2.9.0（不含）之后版本将删除。

    参数：
        - **array** (numpy.ndarray) - 输入数组。

    返回：
        与输入的张量具有相同的数据类型的Tensor。
