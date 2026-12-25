mindspore.from_numpy
=======================

.. py:function:: mindspore.from_numpy(array)

    创建与NumPy数组共享存储的CPU张量，保留数组按元素计的步长。
    对转置数组和间隔切片，修改原数组也会影响张量。若数组只读或多个元素共享同一存储位置，请勿通过张量写入数据。

    参数：
        - **array** (numpy.ndarray) - 输入数组。

    返回：
        与输入数组具有相同数据类型的Tensor。

    异常：
        - **ValueError** - 数组使用非本机字节序、元素字节数非正、步长为负，或字节步长不是元素字节数的整数倍。
