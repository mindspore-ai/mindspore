mindspore.Tensor.size
=====================

.. py:method:: mindspore.Tensor.size
    :property:

    详情请参考 :func:`mindspore.ops.size`。

    .. warning::
        2.9.0（不含）之后版本非兼容性变更：由属性访问修改为 `size(dim=None)` 方法，调用方式会变化。

    对稀疏 Tensor，使用方法形式：``size()`` 返回逻辑形状，``size(dim)`` 返回指定维度的长度。
    ``size`` 本身不表示元素个数；元素个数通过 ``numel()`` 获取。普通稠密 Tensor 仍保留原有属性形式。
