mindspore.Tensor.new
====================

.. py:method:: mindspore.Tensor.new(*args)

    构造 COO Tensor，继承当前 COO Tensor 的 dtype 和设备。

    .. note::
        稀疏数值内核仅支持 CPU PyNative，并依赖 sparse bridge V1；元数据查询和分量访问不需要该桥接库。分量视图共享存储；不支持可微分量的原地更新及高阶梯度。

    参数：
        - **args** (tuple) - 不传参数，或传入 ``(indices, values, size)``；分量约定与 :func:`mindspore.sparse_coo_tensor` 相同，必要时 values 转为 self.dtype。

    返回：
        Tensor，新的 COO Tensor；不传参数时形状为 (0,)，没有已存储条目。

    异常：
        - **TypeError** - self 不是 COO 布局。
        - **TypeError** - args 的元素数不是 0 或 3。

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
        >>> print(s.new().shape)
        (0,)

    .. versionadded:: 3.0
