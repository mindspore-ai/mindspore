mindspore.Tensor.sparse_mask
============================

.. py:method:: mindspore.Tensor.sparse_mask(mask)

    从稠密或 COO Tensor 中提取 COO 掩码已存储坐标处的数值。

    .. note::
        稀疏数值内核仅支持 CPU PyNative，并依赖 sparse bridge V1；元数据查询和分量访问不需要该桥接库。分量视图共享存储；不支持可微分量的原地更新及高阶梯度。

    参数：
        - **mask** (Tensor) - 与 self 逻辑形状相同的 COO Tensor；COO self 的稀疏、稠密维度数须与其兼容。mask 的稀疏维度数决定输出数值块形状。梯度仅传给 self，不对 mask 的结构和数值求导。

    返回：
        Tensor，dtype 为 self.dtype，COO 结构和逻辑形状与 mask 一致；忽略 mask 的数值。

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
        >>> print(s.to_dense().sparse_mask(s).shape)
        (2, 2)

    .. versionadded:: 3.0
