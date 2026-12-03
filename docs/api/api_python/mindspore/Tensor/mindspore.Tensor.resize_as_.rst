mindspore.Tensor.resize_as_
===========================

.. py:method:: mindspore.Tensor.resize_as_(template)

    将 COO Tensor 调整为另一个 COO Tensor 的形状及稀疏、稠密维度数。

    .. note::
        稀疏数值内核仅支持 CPU PyNative，并依赖 sparse bridge V1；元数据查询和分量访问不需要该桥接库。分量视图共享存储；不支持可微分量的原地更新及高阶梯度。

    参数：
        - **template** (Tensor) - 提供目标逻辑形状及稀疏、稠密维度数的 COO Tensor。

    返回：
        Tensor，即 self；不复制 template 的条目，遵循 sparse_resize_ 的限制。

    异常：
        - **TypeError** - self 不是 COO 布局。
        - **TypeError** - template 不是 COO 布局。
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
        >>> print(s.new().resize_as_(s).shape)
        (2, 2)

    .. versionadded:: 3.0
