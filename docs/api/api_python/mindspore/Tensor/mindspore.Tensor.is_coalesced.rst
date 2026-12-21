mindspore.Tensor.is_coalesced
=============================

.. py:method:: mindspore.Tensor.is_coalesced()

    返回 COO 坐标是否已知有序且唯一。

    .. note::
        稀疏数值内核仅支持 CPU PyNative，并依赖 sparse bridge V1；元数据查询和分量访问不需要该桥接库。分量视图共享存储；当前不支持稀疏自动微分。

    返回：
        bool。返回已保存的 coalesced 标志。修改共享索引不会自动更新此标志，也不会检查坐标。应保持索引有序且无重复，或以 ``is_coalesced=False`` 重新构造后调用 ``coalesce()``。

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
        >>> print(s.is_coalesced())
        True

    .. versionadded:: 3.0
