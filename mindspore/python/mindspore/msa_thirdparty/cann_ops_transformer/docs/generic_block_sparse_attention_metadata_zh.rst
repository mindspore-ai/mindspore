cann_ops_transformer.generic_block_sparse_attention_metadata
============================================================

.. py:function:: cann_ops_transformer.generic_block_sparse_attention_metadata(sparse_block_idx, sparse_block_count, num_heads_q, num_heads_kv, head_dim, block_shape, *, cu_seqlens_q=None, cu_seqlens_kv=None, seqused_q=None, seqused_kv=None, max_seqlen_q=-1, max_seqlen_kv=-1, layout_q="TND", layout_kv="PA_BBND", layout_sparse_pattern=4, mask_mode=1, quant_mode=0, softmax_precision=1, win_left=-1, win_right=-1, residual_block_mode=0, is_consistent_topk=False)

    通用块稀疏注意力调度元数据（GenericBlockSparseAttentionMetadata）规划算子：在设备侧预生成
    正向内核消费的 (core, batch, head, block) 工作区间调度表。通过
    ``generic_block_sparse_attention`` 的 ``metadata`` 参数传入。前向契约要求使用本算子生成的
    调度元数据，且调度表依赖下列全部实参，注意力调用的任一实参变化后须重新规划。

    .. note::
        本算子在设备上执行，无 autograd 规则，亦无图模式。
        所有关键字参数必须与正向调用逐字一致，否则调度表与注意力调用不匹配。
        元数据容量沿用上游 Python 桥接的固定 1024 槽 int32 分配。
        原生算子随 CANN 内置 ops-transformer 组件提供；仅有 Python 包装 wheel 不提供该内核。
        共享 MSAdapter 桥接库随 MindSpore 预编译，首次调用时加载，不执行 JIT。

    参数：
        - **sparse_block_idx** (Tensor) - int32 稀疏块索引，``layout_sparse_pattern=4`` 时 shape
          为 ``[num_kv_heads, total_q_blocks, max_kv_block_count]``。
        - **sparse_block_count** (Tensor) - int32 稀疏块计数，shape 为
          ``[num_kv_heads, total_q_blocks]``。
        - **num_heads_q** (int) - query head 数。
        - **num_heads_kv** (int) - KV head 数。
        - **head_dim** (int) - 注意力头维度 ``D``。
        - **block_shape** (sequence[int]) - 稀疏块大小 ``[block_x, block_y]``。

    关键字参数：
        - **cu_seqlens_q** (Tensor，可选) - int64 ``[B+1]`` 累计 query 长度。默认值：``None``。
        - **cu_seqlens_kv** (Tensor，可选) - int64 ``[B+1]`` 累计 KV 长度。默认值：``None``。
        - **seqused_q** (Tensor，可选) - int32 ``[B]`` 实际 query 长度。默认值：``None``。
        - **seqused_kv** (Tensor，可选) - int32 ``[B]`` 实际 KV 长度。默认值：``None``。
        - **max_seqlen_q** (int，可选) - 最大 query 长度，未知传 ``-1``。默认值：``-1``。
        - **max_seqlen_kv** (int，可选) - 最大 KV 长度，未知传 ``-1``。默认值：``-1``。
        - **layout_q** (str，可选) - 正向 query layout。默认值：``"TND"``。
        - **layout_kv** (str，可选) - 正向 KV layout。默认值：``"PA_BBND"``。
        - **layout_sparse_pattern** (int，可选) - 稀疏张量排布选择器，当前仅支持 ``4``。
          默认值：``4``。
        - **mask_mode** (Union[int, MaskMode]，可选) - 正向掩码模式。默认值：``1``。
        - **quant_mode** (Union[int, QuantMode]，可选) - 正向量化模式。默认值：``0``。
        - **softmax_precision** (int，可选) - 正向 softmax 精度。默认值：``1``。
        - **win_left** (int，可选) - 正向窗口左边界。默认值：``-1``。
        - **win_right** (int，可选) - 正向窗口右边界。默认值：``-1``。
        - **residual_block_mode** (Union[int, ResidualBlockMode]，可选) - 正向尾块模式。
          默认值：``0``。
        - **is_consistent_topk** (bool，可选) - 正向 top-k 一致性标志。默认值：``False``。

    返回：
        Tensor，int32 ``[1024]`` 调度元数据。

    异常：
        - **TypeError** - 非 Tensor 传入了要求 Tensor（或 ``None``）的形参。
        - **ValueError** - ``block_shape`` 非法。
        - **RuntimeError** - 共享桥接库或已安装 CANN 原生算子不可用。

    支持平台：
        ``Ascend``
