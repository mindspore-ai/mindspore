mindspore.Tensor.layout
=======================

.. py:attribute:: mindspore.Tensor.layout

    返回逻辑存储布局，该布局独立于设备存储格式。

    .. note::
        稀疏数值内核仅支持 CPU PyNative，并依赖 sparse bridge V1；元数据查询和分量访问不需要该桥接库。分量视图共享存储；不支持可微分量的原地更新及高阶梯度。

    返回：
        TensorLayout，取值为 ``mindspore.strided``、``mindspore.sparse_coo`` 或 ``mindspore.sparse_csr``。

    支持平台：
        ``CPU``

    样例：

    .. code-block:: python

        >>> import mindspore as ms
        >>> from mindspore import Tensor
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("CPU")
        >>> s = ms.sparse_coo_tensor(Tensor([[0, 1], [1, 0]], ms.int64),
        ...                          Tensor([2., 3.], ms.float32), (2, 2)).coalesce()
        >>> print(s.layout == ms.sparse_coo)
        True

    .. versionadded:: 3.0
