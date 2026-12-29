cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad_metadata
===================================================================

.. py:function:: cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad_metadata(num_heads_q, num_heads_k, head_dim, *, cu_seqlens_q=None, cu_seqlens_k=None, seqused_q=None, seqused_k=None, cmp_residual_k=None, batch_size=None, max_seqlen_q=None, max_seqlen_k=None, topk=None, layout_q=None, layout_k=None, mask_mode=None, cmp_ratio=None)

    Lightning Indexer KL 损失反向算子的分核规划算子
    （SparseLightningIndexerKLLossGradMetadata，AI CPU 算子）：根据
    ``sparse_lightning_indexer_kl_loss_grad`` 的输入 shape、layout、mask 和压缩比例信息，计算
    并输出分核切分 metadata。输出结果作为该反向算子的 ``metadata`` 输入使用，可减少主算子
    tiling 阶段对 host array 的访问；主算子传 ``metadata=None`` 时内部自算调度。

    .. note::
        本算子在设备上执行，无 autograd 规则，亦无图模式。
        上游 None 归一化默认值在派发前逐字应用：``batch_size``/``max_seqlen_*``/``topk`` 缺省
        取 ``0``，``layout_*`` 缺省取 ``"BSND"``，``mask_mode`` 缺省取 ``0``，``cmp_ratio``
        缺省取 ``1``；五个可选 Tensor 缺省时以空指针描述符表达"未提供"。本 build 的 AICPU
        规划器从第一个已提供的输入读取 batch，会把 shape 为 ``[0]`` 的占位张量误读为"已提供
        且 batch 为 0"（产出空调度），因此即便上游 torch 桥以空张量占位（``get_valid_tensor``），
        本桥接也必须以空指针表达缺失。
        原生算子随 CANN 内置 ops-transformer 组件提供；仅有 Python 包装 wheel 不提供该内核。
        共享 MSAdapter 桥接库随 MindSpore 预编译，首次调用时加载，不执行 JIT。

    参数：
        - **num_heads_q** (int) - Lightning Indexer 的 query head 数 ``N1``。
        - **num_heads_k** (int) - Lightning Indexer 的 key head 数 ``N2``，当前仅支持 ``1``。
        - **head_dim** (int) - Lightning Indexer 的头维度 ``D``，当前仅支持 ``128``。

    关键字参数：
        - **cu_seqlens_q** (Tensor，可选) - int32 ``[B+1]`` 累计 query 长度；``layout_q="TND"``
          时需要传入。默认值：``None``。
        - **cu_seqlens_k** (Tensor，可选) - int32 ``[B+1]`` 累计 key 长度；``layout_k="TND"``
          时需要传入。默认值：``None``。
        - **seqused_q** (Tensor，可选) - int32 ``[B]`` 实际 query 长度。默认值：``None``。
        - **seqused_k** (Tensor，可选) - int32 ``[B]`` 实际 key 长度。默认值：``None``。
        - **cmp_residual_k** (Tensor，可选) - int32 ``[B]`` 压缩残差；``mask_mode=3`` 且
          ``cmp_ratio != 1`` 时需要传入。默认值：``None``。
        - **batch_size** (int，可选) - batch 大小 ``B``。默认值：``None``。
        - **max_seqlen_q** (int，可选) - 最大 query 长度。默认值：``None``。
        - **max_seqlen_k** (int，可选) - 最大 key 长度。默认值：``None``。
        - **topk** (int，可选) - 稀疏 top-k 宽度 ``K``。默认值：``None``。
        - **layout_q** (str，可选) - query 侧 layout，``"BSND"`` 或 ``"TND"``。
          默认值：``None``。
        - **layout_k** (str，可选) - key 侧 layout，``"BSND"`` 或 ``"TND"``。
          默认值：``None``。
        - **mask_mode** (int，可选) - mask 模式。默认值：``None``。
        - **cmp_ratio** (int，可选) - 压缩比，取值范围 ``1``~``128``。默认值：``None``。

    返回：
        Tensor，int32 ``[64]`` 分核调度元数据。Ascend 950PR/950DT 上的字段布局为 ``[0]``
        totalNum、``[1]`` formerCoreProcessNum、``[2]`` remainCoreProcessNum、``[3]``
        remainCoreNum、``[4]`` usedCoreNum；各产品字段表见随附的上游 aclnn 文档。

    异常：
        - **TypeError** - 非 Tensor 传入了要求 Tensor（或 ``None``）的形参。
        - **RuntimeError** - 共享桥接库或已安装 CANN 原生算子不可用。

    支持平台：
        ``Ascend``
