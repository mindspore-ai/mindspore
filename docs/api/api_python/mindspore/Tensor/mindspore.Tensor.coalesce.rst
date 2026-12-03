mindspore.Tensor.coalesce
=========================

.. py:method:: mindspore.Tensor.coalesce()

    对 COO 坐标排序，并累加重复坐标的数值块。

    .. note::
        稀疏数值内核仅支持 CPU PyNative，并依赖 sparse bridge V1；元数据查询和分量访问不需要该桥接库。分量视图共享存储；不支持可微分量的原地更新及高阶梯度。

    返回：
        Tensor，逻辑形状和 dtype 不变的合并后 COO Tensor；已经合并时返回 self。

    异常：
        - **TypeError** - self 不是 COO 布局。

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
        >>> print(s.coalesce() is s)
        True

    .. versionadded:: 3.0
