mindspore.Tensor.to_dense
=========================

.. py:method:: mindspore.Tensor.to_dense(dtype=None, *, masked_grad=True)

    将稀疏条目转换为稠密 Tensor，并累加重复坐标。

    .. note::
        稀疏数值内核仅支持 CPU PyNative，并依赖 sparse bridge V1；元数据查询和分量访问不需要该桥接库。分量视图共享存储；不支持可微分量的原地更新及高阶梯度。

    参数：
        - **dtype** (Union[mindspore.dtype, None]) - 输出 dtype；默认 ``None``，保持 self.dtype。

    关键字参数：
        - **masked_grad** (bool) - 是否仅保留已存储坐标处的反向梯度；False 时保留完整稠密梯度。默认 ``True``。

    返回：
        Tensor，逻辑形状不变，采用请求的 dtype；稠密输入且 dtype 不变时返回自身。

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
        >>> print(s.to_dense().shape)
        (2, 2)

    .. versionadded:: 3.0
