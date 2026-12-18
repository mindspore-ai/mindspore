mindspore.mint.npu.npu_gather_backward
======================================

.. py:function:: mindspore.mint.npu.npu_gather_backward(grad, self_size, dim, index, sparse_grad)

    计算 Ascend NPU 上 gather 的反向：先按 ``self_size`` 创建全零张量，再沿 ``dim`` 以 ``index``
    将 ``grad`` 累加到对应位置，等价于 ``zeros(self_size).scatter_add(dim, index, grad)``。

    .. note::
        仅支持 Ascend PyNative 模式。当前仅实现稠密输出（``sparse_grad=False``）；
        ``sparse_grad=True``（COO 稀疏输出）暂不支持，会抛出 ``ValueError``。
        该算子本身为反向算子，不对外提供二阶自动微分。

    参数：
        - **grad** (Tensor) - 反向传播的梯度张量，数据类型为 float16 或 float32。
        - **self_size** (Union[tuple[int], list[int]]) - 被 gather 的原始输入形状，各维度须为非负整数。
        - **dim** (int) - 执行 scatter-add 的维度，取值范围为 :math:`[-rank, rank)`，其中 ``rank`` 为 ``self_size`` 的长度。
        - **index** (Tensor) - gather 使用的索引，数据类型为 int32 或 int64，shape 须与 ``grad`` 相同，
          取值须位于 :math:`[0, self\_size[dim])` 范围内。
        - **sparse_grad** (bool) - 是否返回 COO 稀疏张量。当前仅支持 ``False``。

    返回：
        Tensor，反向梯度，shape 为 ``self_size``，数据类型与 ``grad`` 相同。

    异常：
        - **TypeError** - ``index`` 的数据类型不是 int32 或 int64。
        - **ValueError** - ``self_size`` 含负维度，或 ``grad`` 与 ``index`` 的秩或形状不一致。
        - **ValueError** - ``dim`` 超出 :math:`[-rank, rank)` 范围。
        - **ValueError** - ``sparse_grad=True``。

    支持平台：
        ``Ascend``

    样例：

    .. code-block::

        >>> import numpy as np
        >>> import mindspore as ms
        >>> from mindspore import mint
        >>> grad = ms.Tensor(np.ones((2, 3), np.float32))
        >>> index = ms.Tensor(np.array([[0, 1, 2], [1, 2, 3]], np.int64))
        >>> y = mint.npu.npu_gather_backward(grad, (4, 3), 0, index, False)
        >>> print(y.shape)
        (4, 3)
