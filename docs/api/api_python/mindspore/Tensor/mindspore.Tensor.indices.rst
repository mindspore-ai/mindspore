mindspore.Tensor.indices
========================

.. py:method:: mindspore.Tensor.indices()

    返回合并后 COO 索引的共享视图，该视图不可微。

    .. note::
        稀疏数值内核仅支持 CPU PyNative，并依赖 sparse bridge V1；元数据查询和分量访问不需要该桥接库。分量视图共享存储；不支持可微分量的原地更新及高阶梯度。

    返回：
        int64 Tensor，形状为 ``(sparse_dim, nnz)``；第 k 列是 values 第 k 项对应的坐标。

    异常：
        - **TypeError** - self 不是 COO 布局。
        - **RuntimeError** - self 为未合并的 COO Tensor；请先调用 coalesce()。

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
        >>> print(s.indices().shape)
        (2, 2)

    .. versionadded:: 3.0
