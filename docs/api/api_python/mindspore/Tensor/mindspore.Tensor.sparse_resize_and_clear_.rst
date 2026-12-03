mindspore.Tensor.sparse_resize_and_clear_
=========================================

.. py:method:: mindspore.Tensor.sparse_resize_and_clear_(size, sparse_dim, dense_dim)

    调整 COO Tensor 的形状并清除所有已存储条目。

    .. note::
        稀疏数值内核仅支持 CPU PyNative，并依赖 sparse bridge V1；元数据查询和分量访问不需要该桥接库。分量视图共享存储；不支持可微分量的原地更新及高阶梯度。

    参数：
        - **size** (Union[tuple[int], list[int]]) - 非负逻辑维度。
        - **sparse_dim** (int) - 稀疏维度数，sparse_dim + dense_dim 必须等于 len(size)。
        - **dense_dim** (int) - 尾部稠密维度数。

    返回：
        Tensor，即 self；形状和维度数按参数更新，dtype 不变，条目数为零。与 sparse_resize_ 不同，该方法允许缩小及改变维度数。不支持可微 resize。

    异常：
        - **TypeError** - self 不是 COO 布局。
        - **RuntimeError** - self 需要梯度，或请求的 resize 不符合 COO 的限制。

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
        >>> print(s.sparse_resize_and_clear_((1, 1), 2, 0)._nnz())
        0

    .. versionadded:: 3.0
