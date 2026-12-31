cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad
==========================================================

.. py:function:: cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad(q, k, w, sparse_indices, attn_softmax_l1_norm, *, cu_seqlens_q=None, cu_seqlens_k=None, seqused_q=None, seqused_k=None, cmp_residual_k=None, metadata=None, layout_q="TND", layout_k="TND", mask_mode=3, cmp_ratio=1)

    Lightning Indexer KL 损失的反向计算算子（SparseLightningIndexerKLLossGrad）：接收 Lightning
    Indexer 分支的 q、k、w、sparseIndices，以及主 Attention 分支预先计算得到的目标分布
    ``attn_softmax_l1_norm``，计算并输出 dq、dk、dw 和 softmaxOut。与在 kernel 内部重算主
    Attention ``Q @ K -> softmax -> reduce/l1 norm`` 的旧路径相比，本接口的目标分布由输入直接
    提供，softmaxOut 可用于后续 loss 计算。

    计算公式：

    - 取 Top-k 的 Indexer logits：:math:`S_{t,:} = q_{t,:} @ K_{\operatorname{topk}(t),:}^T`，
      :math:`I_{t,:} = W_{t,:} @ \mathrm{ReLU}(S_{t,:})`，其中 :math:`\operatorname{topk}(t)`
      由 sparseIndices 给出。
    - Indexer 分支 softmax 输出：:math:`y_{t,:} = \operatorname{Softmax}(I_{t,:})`，写出到
      softmaxOut。
    - 目标分布 p 由 ``attn_softmax_l1_norm`` 输入提供（主 attention score 沿 head 平均、不沿
      上下文 L1 归一化）；对应 KL loss :math:`L_{t} = Z_{t} D_{KL}(t_{t,:} \| y_{t,:})` 的梯度
      为 :math:`dI_{t,:} = y_{t,:} \cdot Z_{t} - p_{t,:}`。
    - 链式法则：:math:`dW_{t,:} = dI_{t,:} @ \mathrm{ReLU}(S_{t,:})^T`，
      :math:`dq_{t,:} = dS_{t,:} @ K_{\operatorname{topk}(t),:}`，
      :math:`dK_{\operatorname{topk}(t),:} = (dS_{t,:})^T @ q_{t,:}`。dK 写回时按 sparseIndices
      指向的 key 位置 scatter-add，无效 top-k 位置不参与计算。

    .. note::
        本算子在设备上执行，仅提供 PyNative 原生反向执行；该反向阶段自身没有 autograd 规则，
        也不覆盖高阶梯度。
        ``metadata`` 建议传入
        ``sparse_lightning_indexer_kl_loss_grad_metadata`` 预生成的分核信息，可减少主算子
        tiling 阶段对 host array 的访问；传 ``None`` 时主算子内部自算调度。
        原生算子随 CANN 内置 ops-transformer 组件提供；仅有 Python 包装 wheel 不提供该内核。
        共享 MSAdapter 桥接库随 MindSpore 预编译，首次调用时加载，不执行 JIT。

    参数：
        - **q** (Tensor) - Lightning Indexer 分支的 query 输入，float16 或 bfloat16，shape 为
          ``(B, S1, N1, D)``（BSND）或 ``(T1, N1, D)``（TND）。
        - **k** (Tensor) - Lightning Indexer 分支的 key 输入，数据类型与 q 一致，当前仅支持
          ``N2 = 1``。
        - **w** (Tensor) - Indexer logits 的 head 权重，float32，shape 为 ``(B, S1, N1)`` 或
          ``(T1, N1)``。
        - **sparse_indices** (Tensor) - 每个 query 对应的 top-k key 下标，int32，shape 为
          ``(B, S1, N2, K)`` 或 ``(T1, N2, K)``；每行有效值排列在前，无效位置仅在尾部填充
          ``-1``，同一行内有效下标不得重复。
        - **attn_softmax_l1_norm** (Tensor) - 主 Attention 分支预先计算出的目标分布，float32，
          维度与 sparseIndices 一致；无效 top-k 位置建议置零。

    关键字参数：
        - **cu_seqlens_q** (Tensor，可选) - int32 ``[B+1]`` 累计 query 长度；``layout_q="TND"``
          时必须传入。默认值：``None``。
        - **cu_seqlens_k** (Tensor，可选) - int32 ``[B+1]`` 累计 key 长度；``layout_k="TND"``
          时必须传入。默认值：``None``。
        - **seqused_q** (Tensor，可选) - int32 ``[B]`` 每个 batch 实际使用的 query 长度。
          默认值：``None``。
        - **seqused_k** (Tensor，可选) - int32 ``[B]`` 每个 batch 实际使用的 key 长度。
          默认值：``None``。
        - **cmp_residual_k** (Tensor，可选) - int32 ``[B]`` 压缩残差；``mask_mode=3`` 且
          ``cmp_ratio != 1`` 时需要传入。默认值：``None``。
        - **metadata** (Tensor，可选) - int32 ``[64]``，由
          ``sparse_lightning_indexer_kl_loss_grad_metadata`` 生成的分核信息。默认值：``None``。
        - **layout_q** (str，可选) - q、w、sparse_indices、attn_softmax_l1_norm、dq、dw、
          softmaxOut 的 layout，仅支持 ``"BSND"`` 和 ``"TND"``。默认值：``"TND"``。
        - **layout_k** (str，可选) - k 和 dk 的 layout，仅支持 ``"BSND"`` 和 ``"TND"``。
          默认值：``"TND"``。
        - **mask_mode** (int，可选) - mask 模式；上游产品表支持 ``0``（defaultMask）与
          ``3``（rightDownCausal）。默认值：``3``。
        - **cmp_ratio** (int，可选) - 压缩比，取值范围 ``1``~``128``。默认值：``1``。

    返回：
        tuple[Tensor, Tensor, Tensor, Tensor]，依次为 q 的梯度 dq（同 q 的 shape 与 dtype）、
        k 的梯度 dk（同 k）、w 的梯度 dw（float32，同 w）与 Indexer 分支 softmax 输出
        softmaxOut（float32，同 attn_softmax_l1_norm）。

    异常：
        - **TypeError** - 非 Tensor 传入了要求 Tensor（或 ``None``）的形参。
        - **RuntimeError** - 共享桥接库或已安装 CANN 原生算子不可用，或原生算子拒绝芯片相关
          约束。

    支持平台：
        ``Ascend``
