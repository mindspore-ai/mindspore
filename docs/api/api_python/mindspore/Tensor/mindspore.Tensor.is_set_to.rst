mindspore.Tensor.is_set_to
==========================

.. py:method:: mindspore.Tensor.is_set_to(tensor) -> bool

    判断当前Tensor与 `tensor` 是否指向同一存储空间的相同视图。

    .. versionadded:: 3.0

    两个Tensor需共享存储空间，并具有相同的存储大小、物理布局、偏移量、形状和步幅。只改变格式标签且保留原有密集布局时，比较结果不变。
    比较时仅读取元数据，不读取元素值。仅支持PyNative模式。

    参数：
        - **tensor** (Tensor) - 与当前Tensor比较的步幅布局Tensor，形状和数据类型不限。

    返回：
        bool，若两个Tensor共享存储且上述元数据相同，则返回 ``True`` ，否则返回 ``False`` 。

    异常：
        - **TypeError** - 如果 `tensor` 不是Tensor。
