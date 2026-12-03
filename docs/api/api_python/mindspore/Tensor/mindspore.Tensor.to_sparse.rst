mindspore.Tensor.to_sparse
==========================

.. py:method:: mindspore.Tensor.to_sparse(sparse_dim=None)

    将稠密、COO 或 CSR Tensor 转换为 COO 存储。

    .. note::
        稀疏数值内核仅支持 CPU PyNative，并依赖 sparse bridge V1；元数据查询和分量访问不需要该桥接库。分量视图共享存储；不支持可微分量的原地更新及高阶梯度。

    参数：
        - **sparse_dim** (Union[int, None]) - 稀疏维度数。默认 ``None``，COO 保持原稀疏维度数，稠密或 CSR 输入使用 self.ndim。非标量稠密输入要求 1 <= sparse_dim <= self.ndim，标量使用 0；已有 COO 不支持改变稀疏维度数。

    返回：
        Tensor，COO 布局，逻辑形状和 dtype 不变；尾部稠密维度组成数值块。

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
        >>> print(s.to_dense().to_sparse().layout == ms.sparse_coo)
        True

    .. versionadded:: 3.0
