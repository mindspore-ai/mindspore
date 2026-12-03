mindspore.mint.sparse_coo_tensor
================================

.. py:function:: mindspore.mint.sparse_coo_tensor(indices, values, size=None, *, dtype=None, device=None, is_coalesced=None, check_invariants=False)

    创建普通 :class:`mindspore.Tensor` 类型的 COO 稀疏张量，布局为 ``mindspore.sparse_coo``。
    第 ``k`` 个条目由 ``indices[:, k]`` 定位，``values[k]`` 为对应的标量或稠密块。
    重复坐标在逻辑上求和；``coalesce()`` 对条目排序并合并重复项。

    仅支持 CPU PyNative。计算需要提供 sparse bridge V1 的 ``mindspore_op_plugin``。
    兼容的输入组件共享存储，dtype/device 转换可能复制数据。``values()`` 可微，``_values()`` 断开梯度，二者均共享存储。
    不支持组件视图的可微原地修改、高阶梯度、JIT 或隐式稠密化。

    非标量稀疏输出求导需要显式指定梯度敏感度，也可先归约为标量损失。
    带梯度的 ``copy_`` 不支持改变逻辑形状。

    参数：
        - **indices** (Union[Tensor, list, numpy.ndarray]) - 形状为 ``(sparse_dim, nnz)`` 的坐标，转换为 int64。
        - **values** (Union[Tensor, list, numpy.ndarray]) - 形状为 ``(nnz, *dense_shape)`` 的数值；浮点数值支持一阶梯度。
        - **size** (Union[tuple[int], list[int], None]，可选) - 逻辑形状，为稀疏维度和稠密尾维的拼接。默认 ``None``，按各坐标行最大值推导稀疏维度。

    关键字参数：
        - **dtype** (Union[mindspore.dtype, None]，可选) - 数值类型，默认 ``None``，保留输入数值类型。
        - **device** (Union[str, None]，可选) - 组件设备，仅支持 CPU。默认 ``None``，Tensor 输入保留设备。
        - **is_coalesced** (Union[bool, None]，可选) - 声明坐标有序且唯一。默认 ``None``，仅条目数小于 2 时标记为已合并。
        - **check_invariants** (bool，可选) - 检查索引范围及已声明的有序唯一性。默认 ``False``，调用者保证索引有效。始终检查元数据。

    返回：
        Tensor，逻辑形状为 `size`，dtype 为数值类型，布局为 COO。

    异常：
        - **TypeError** - 组件为稀疏张量或参数类型不合法。
        - **ValueError** - 元数据、索引类型或设备不匹配。
        - **RuntimeError** - 模式、后端不支持或索引不变量检查失败。
