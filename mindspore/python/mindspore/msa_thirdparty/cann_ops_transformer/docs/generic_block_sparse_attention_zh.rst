cann_ops_transformer.generic_block_sparse_attention
===================================================

.. py:function:: cann_ops_transformer.generic_block_sparse_attention(q, k, v, sparse_block_idx, sparse_block_count, block_shape, *, metadata=None, attn_mask=None, q_dequant_scale=None, k_dequant_scale=None, v_dequant_scale=None, p_quant_scale=None, cu_seqlens_q=None, cu_seqlens_kv=None, seqused_q=None, seqused_kv=None, block_table=None, layout_q="TND", layout_kv="PA_BBND", layout_sparse_pattern=4, softmax_scale=0.0, mask_mode=1, quant_mode=0, dst_type_max=0.0, softmax_precision=1, win_left=-1, win_right=-1, return_softmax_lse=False, residual_block_mode=0, is_consistent_topk=False, attention_out_dtype=None)

    通用块稀疏注意力（GenericBlockSparseAttention）正向算子，沿序列轴以任意粒度的块稀疏模式
    计算缩放点积注意力：``sparse_block_idx`` 指定每个 query token 选择的 KV 块，
    ``sparse_block_count`` 指定每个 query token 保留的 KV 块数量，无效位置以 ``-1`` 填充并跳过；
    同一 GQA 分组内的 query head 共享稀疏模式。

    .. note::
        仅支持 Ascend PyNative 执行；输出附带一阶 autograd 规则，但原生反向契约（pattern 0
        批量稀疏索引、无调度元数据与注意力掩码、Q/KV 同为稠密 layout、precision 0、
        ``residual_block_mode=1``、非空 FP32 ``softmax_lse``）无法由本正向内核接受的配置产生，
        autograd 反向会对不满足契约的配置给出逐项诊断并拒绝执行，通过自动求导入口做训练
        不可用；反向须以符合反向契约的输入直接调用 ``generic_block_sparse_attention_grad``
        （见其文档）。不支持对返回的 ``softmax_lse`` 求梯度，亦不含图模式和高阶梯度。
        按上游产品支持表，Ascend 950PR/950DT 系列、Atlas A3 与 Atlas A2 系列支持本算子；
        量化路径（``quant_mode``）、layout 组合、``headDim`` 范围、``topK`` 上限与块大小范围等
        芯片相关约束由原生算子裁决，本接口不做重复校验。
        ``layout_sparse_pattern`` 当前仅支持 ``4``；``TND`` 布局需传入 int64 的
        ``cu_seqlens_q``（KV 为 ``TND`` 时还需 ``cu_seqlens_kv``）；KV 为分页布局时需传入
        ``block_table``；前向契约要求传入 ``generic_block_sparse_attention_metadata`` 生成的
        ``metadata``。
        原生算子随 CANN 内置 ops-transformer 组件提供；仅有 Python 包装 wheel 不提供该内核。
        共享 MSAdapter 桥接库随 MindSpore 预编译，首次调用时加载，不执行 JIT。

    参数：
        - **q** (Tensor) - Query，非量化路径为 float16 或 bfloat16，layout 支持 ``TND``
          ``[T, N, D]``、``BSND`` ``[B, S, N, D]``、``BNSD`` ``[B, N, S, D]``。
        - **k** (Tensor) - Key，layout 支持 ``TND``/``BSND``/``BNSD`` 稠密存储或
          ``PA_BBND``/``PA_BNBD`` 分页 KV Cache。
        - **v** (Tensor) - Value，shape 跟随 ``k``。
        - **sparse_block_idx** (Tensor) - int32 每 query token 选择的 KV 块索引，
          ``layout_sparse_pattern=4`` 时 shape 为 ``[num_kv_heads, total_q_blocks, max_kv_block_count]``，
          无效位置填 ``-1``。
        - **sparse_block_count** (Tensor) - int32 每 query token 保留的块数，shape 为
          ``[num_kv_heads, total_q_blocks]``。
        - **block_shape** (sequence[int]) - 稀疏块大小 ``[block_x, block_y]``，非 union 场景为
          ``[1, block_y]``。

    关键字参数：
        - **metadata** (Tensor，可选) - ``generic_block_sparse_attention_metadata`` 预生成的调度
          元数据。前向契约要求传入生成的调度元数据，且注意力调用的任一实参变化后须重新规划。
          默认值：``None``。
        - **attn_mask** (Tensor，可选) - 额外掩码；``mask_mode=3``（union）必须传入 int32/bool
          exact mask。默认值：``None``。
        - **q_dequant_scale** (Tensor，可选) - Q 反量化 scale，``quant_mode=4`` 必传。
          默认值：``None``。
        - **k_dequant_scale** (Tensor，可选) - K 反量化 scale，``quant_mode=4``、``quant_mode=8``
          必传。默认值：``None``。
        - **v_dequant_scale** (Tensor，可选) - V 反量化 scale，``quant_mode=4``、``quant_mode=8``
          必传。默认值：``None``。
        - **p_quant_scale** (Tensor，可选) - P 量化 scale。默认值：``None``。
        - **cu_seqlens_q** (Tensor，可选) - int64 ``[B+1]`` 累计 query 长度，``TND`` 必传。
          默认值：``None``。
        - **cu_seqlens_kv** (Tensor，可选) - int64 ``[B+1]`` 累计 KV 长度，KV 为 ``TND`` 时必传。
          默认值：``None``。
        - **seqused_q** (Tensor，可选) - int32 ``[B]`` 实际 query 长度。默认值：``None``。
        - **seqused_kv** (Tensor，可选) - int32 ``[B]`` 实际 KV 长度。默认值：``None``。
        - **block_table** (Tensor，可选) - int32 分页 KV 页表，分页布局必传。默认值：``None``。
        - **layout_q** (str，可选) - ``"TND"``、``"BSND"`` 或 ``"BNSD"``。默认值：``"TND"``。
        - **layout_kv** (str，可选) - ``"TND"``、``"BSND"``、``"BNSD"``、``"PA_BBND"`` 或
          ``"PA_BNBD"``。默认值：``"PA_BBND"``。
        - **layout_sparse_pattern** (int，可选) - 稀疏张量排布选择器，当前仅支持 ``4``。
          默认值：``4``。
        - **softmax_scale** (float，可选) - 注意力缩放系数，``0.0`` 表示使用 :math:`1/\sqrt{D}`。
          默认值：``0.0``。
        - **mask_mode** (Union[int, MaskMode]，可选) - ``0`` 非因果、``1`` causal、``2`` window、
          ``3`` union。默认值：``MaskMode.CAUSAL``。
        - **quant_mode** (Union[int, QuantMode]，可选) - 量化模式选择器，取值 ``0`` 到 ``8``。
          默认值：``QuantMode.NO_QUANT``。
        - **dst_type_max** (float，可选) - ``quant_mode=4`` 的 P cast 钳位值，``0.0`` 表示使用
          默认值。默认值：``0.0``。
        - **softmax_precision** (int，可选) - ``0`` 表示 FP32 softmax 分数，``1`` 表示按输出
          dtype 取舍。默认值：``1``。
        - **win_left** (int，可选) - ``mask_mode=2`` 的窗口左边界。默认值：``-1``。
        - **win_right** (int，可选) - ``mask_mode=2`` 的窗口右边界。默认值：``-1``。
        - **return_softmax_lse** (bool，可选) - 是否同时返回 FP32 log-sum-exp。
          默认值：``False``。
        - **residual_block_mode** (Union[int, ResidualBlockMode]，可选) - 尾部不完整 KV 块的参与
          方式。默认值：``ResidualBlockMode.MARKED_BY_SPARSE_BLK_IDX``。
        - **is_consistent_topk** (bool，可选) - 跨 query head 保持一致 top-k。默认值：``False``。
        - **attention_out_dtype** (dtype，可选) - 输出 dtype，仅接受 ``mindspore.float16`` 或
          ``mindspore.bfloat16``；``quant_mode != 0`` 时必传，非量化路径未指定时回退到 ``q`` 的
          dtype。默认值：``None``。

    返回：
        tuple[Tensor, Tensor]，依次为注意力输出与 softmax log-sum-exp。输出 shape 与 ``q`` 一致
        （dtype 由 ``attention_out_dtype`` 或 ``q`` 决定）；``return_softmax_lse=False`` 时 LSE
        为空 Tensor。

    异常：
        - **TypeError** - 非 Tensor 传入了要求 Tensor（或 ``None``）的形参，或
          ``attention_out_dtype`` 超出 float16/bfloat16。
        - **ValueError** - ``block_shape`` 非法，或量化配置不完整（``quant_mode=4`` 缺三个反量化
          scale、``quant_mode=8`` K/V dtype 不一致或缺 K/V scale），或量化路径未指定
          ``attention_out_dtype``。
        - **RuntimeError** - 共享桥接库或已安装 CANN 原生算子不可用，或原生算子拒绝芯片相关约束
          （layout 组合、``D`` 范围、量化矩阵等）；autograd 反向在不满足原生反向契约时抛出
          逐项诊断的 ``RuntimeError``。

    支持平台：
        ``Ascend``

    样例：

    >>> import numpy as np
    >>> import mindspore as ms
    >>> import msadapter as torch
    >>> from cann_ops_transformer import generic_block_sparse_attention, \
    ...     generic_block_sparse_attention_metadata
    >>> ms.set_context(mode=ms.PYNATIVE_MODE)
    >>> ms.set_device("Ascend", 0)
    >>> q_len, kv_len, n, d, page = 8, 64, 2, 128, 128
    >>> cu_q = torch.tensor(np.array([0, q_len], dtype=np.int64))
    >>> seq_kv = torch.tensor(np.array([kv_len], dtype=np.int32))
    >>> q = torch.randn((q_len, n, d), dtype=torch.float16)
    >>> pages = (kv_len + page - 1) // page
    >>> k_page = torch.randn((pages, page, n, d), dtype=torch.float16)
    >>> v_page = torch.randn((pages, page, n, d), dtype=torch.float16)
    >>> table = torch.tensor(np.arange(pages, dtype=np.int32).reshape(1, pages))
    >>> idx = torch.zeros((1, q_len, pages), dtype=torch.int32)
    >>> cnt = torch.full((1, q_len), pages, dtype=torch.int32)
    >>> metadata = generic_block_sparse_attention_metadata(
    ...     idx, cnt, n, 1, d, [1, page], cu_seqlens_q=cu_q, seqused_kv=seq_kv,
    ...     max_seqlen_q=q_len, max_seqlen_kv=kv_len, layout_kv="PA_BBND", mask_mode=1)
    >>> attn, lse = generic_block_sparse_attention(q, k_page, v_page, idx, cnt, [1, page],
    ...     metadata=metadata, cu_seqlens_q=cu_q, seqused_kv=seq_kv, block_table=table,
    ...     layout_kv="PA_BBND", softmax_scale=d ** -0.5, mask_mode=1)
    >>> print(tuple(attn.shape))
    (8, 2, 128)
