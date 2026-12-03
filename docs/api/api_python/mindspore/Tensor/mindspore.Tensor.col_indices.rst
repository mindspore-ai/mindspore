mindspore.Tensor.col_indices
============================

.. py:method:: mindspore.Tensor.col_indices()

    返回 CSR 列索引的共享视图。

    .. note::
        稀疏数值内核仅支持 CPU PyNative，并依赖 sparse bridge V1；元数据查询和分量访问不需要该桥接库。分量视图共享存储；不支持可微分量的原地更新及高阶梯度。

    返回：
        int32 或 int64 Tensor，形状为 ``(nnz,)``；第 k 项是 values[k] 对应的列号。

    异常：
        - **TypeError** - self 不是 CSR 布局。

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
        >>> print(s.to_sparse_csr().col_indices().shape)
        (2,)

    .. versionadded:: 3.0
