mindspore.mint.sparse_csr_tensor
================================

.. py:function:: mindspore.mint.sparse_csr_tensor(crow_indices, col_indices, values, size=None, *, dtype=None, device=None, check_invariants=False)

    创建普通 :class:`mindspore.Tensor` 类型的二维标量 CSR 张量，布局为 ``mindspore.sparse_csr``。
    行 ``r`` 使用 ``[crow_indices[r], crow_indices[r + 1])`` 内的条目；条目 ``k`` 的列号和值分别为 ``col_indices[k]`` 和 ``values[k]``。
    ``is_sparse_csr`` 返回 ``True``，而仅表示 COO 的 ``is_sparse`` 返回 ``False``。

    仅支持 CPU PyNative，计算需要提供 sparse bridge V1 的 ``mindspore_op_plugin``。
    不支持批量 CSR、稠密值块、高阶梯度或组件视图的可微原地修改。
    兼容的组件共享存储；索引不可微，浮点数值支持一阶梯度。

    非标量稀疏输出求导需要显式指定梯度敏感度，也可先归约为标量损失。
    带梯度的 ``copy_`` 不支持改变逻辑形状。

    参数：
        - **crow_indices** (Union[Tensor, list, numpy.ndarray]) - 形状为 ``(rows + 1,)`` 的 int32/int64 行指针。
        - **col_indices** (Union[Tensor, list, numpy.ndarray]) - 形状为 ``(nnz,)`` 的列号，类型与行指针相同。
        - **values** (Union[Tensor, list, numpy.ndarray]) - 形状为 ``(nnz,)`` 的数值。
        - **size** (Union[tuple[int], list[int], None]，可选) - 逻辑 ``(rows, columns)``。默认 ``None``，按行指针长度和最大列号推导。

    关键字参数：
        - **dtype** (Union[mindspore.dtype, None]，可选) - 数值类型，默认 ``None``，保留输入数值类型。
        - **device** (Union[str, None]，可选) - 组件设备，仅支持 CPU。默认 ``None``，Tensor 输入保留设备。
        - **check_invariants** (bool，可选) - 检查行指针端点及单调性、列号范围和顺序。默认 ``False``，调用者保证索引有效。始终检查元数据。

    返回：
        Tensor，逻辑形状为 `size`，dtype 为数值类型，布局为 CSR。

    异常：
        - **TypeError** - 组件为稀疏张量或参数类型不合法。
        - **ValueError** - 元数据、索引类型或设备不匹配。
        - **RuntimeError** - 模式、后端不支持或索引不变量检查失败。
