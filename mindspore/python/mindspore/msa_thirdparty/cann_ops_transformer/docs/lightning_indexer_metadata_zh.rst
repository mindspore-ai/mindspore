cann_ops_transformer.lightning_indexer_metadata
===============================================

.. py:function:: cann_ops_transformer.lightning_indexer_metadata(num_heads_q, num_heads_k, head_dim, topk, *, cu_seqlens_q=None, cu_seqlens_k=None, seqused_q=None, seqused_k=None, cmp_residual_k=None, batch_size=0, max_seqlen_q=-1, max_seqlen_k=-1, layout_q="BSND", layout_k="BSND", mask_mode=0, cmp_ratio=1)

    生成 ``lightning_indexer`` 的负载均衡任务划分元数据。

    该接口是上游 ``lightning_indexer`` 的前置接口，本身不执行注意力计算；
    它在 AI CPU 上根据输入规格计算每个 AI Core 应处理的 batch、head 以及
    Q/K 分块起止范围，输出供 ``lightning_indexer`` 使用的 ``metadata``。

    .. note::
        仅支持 Ascend PyNative 裸前向，接口确定性执行，无 autograd 规则。
        需要安装提供 ops-transformer ``LightningIndexerV2Metadata`` AI CPU 算子的
        CANN 版本；仅安装 Python 包 ``cann_ops_transformer`` 不提供该内核。
        共享 MSAdapter 桥接库随 Ascend MindSpore 预编译，首次调用时加载，不执行 JIT。
        输出 ``metadata`` 的元素数由实际安装的 CANN 原生产物决定；当前验证的
        按 ops-transformer 组件 ABI 分配：9.2.0/9.2.1 返回 ``(1024,)``，9.3.0 发布线
        （包含 9.3.0-beta.1）返回 ``(2048,)``，不按芯片型号决定。
        9.2.0/9.2.1 的已初始化前缀为 ``864`` 个 int32；下述 ``1280`` 前缀属于 9.3.0 ABI。
        内核只写入自身 ``LiV2Metadata`` 结构覆盖的前缀
        （已安装 CANN 9.3.0-beta.1 内核为 ``80`` 个 AI Core × ``8`` +
        ``80`` 个 AI Vector Core × ``8`` = ``1280`` 个 int32）；
        ``1280`` 之后的元素由内核从不写入，其内容未定义，不属于算子契约。

    参数：
        - **num_heads_q** (int) - q 的 head 数，当前支持 ``[1, 64]``。
        - **num_heads_k** (int) - k 的 head 数，当前仅支持 ``1``。
        - **head_dim** (int) - 注意力头维度，当前仅支持 ``128``。
        - **topk** (int) - 每个 q token 保留的 key token 数，当前支持 ``[1, 8192]``。

    关键字参数：
        - **cu_seqlens_q** (Tensor，可选) - int32、shape 为 ``(B+1,)`` 的 q 前缀和，
          ``layout_q`` 为 ``TND`` 时必传。默认值： ``None``。
        - **cu_seqlens_k** (Tensor，可选) - int32、shape 为 ``(B+1,)`` 的 k 前缀和，
          ``layout_k`` 为 ``TND`` 时必传。默认值： ``None``。
        - **seqused_q** (Tensor，可选) - int32、shape 为 ``(B,)`` 的 q 实际长度。
          默认值： ``None``。
        - **seqused_k** (Tensor，可选) - int32、shape 为 ``(B,)`` 的 k 实际长度。
          默认值： ``None``。
        - **cmp_residual_k** (Tensor，可选) - int32、shape 为 ``(B,)`` 的压缩余数，
          ``cmp_ratio`` 不为 1 且 ``mask_mode`` 为 3 时必传。默认值： ``None``。
        - **batch_size** (int，可选) - batch 数，默认 ``0`` 表示由描述符推导。
          默认值： ``0``。
        - **max_seqlen_q** (int，可选) - q 最长序列，``-1`` 表示任意长度。
          默认值： ``-1``。
        - **max_seqlen_k** (int，可选) - k 最长序列，``-1`` 表示任意长度。
          默认值： ``-1``。
        - **layout_q** (str，可选) - ``"BSND"`` 或 ``"TND"``。默认值： ``"BSND"``。
        - **layout_k** (str，可选) - ``"BSND"``、``"TND"`` 或 ``"PA_BBND"``。
          默认值： ``"BSND"``。
        - **mask_mode** (int，可选) - ``0`` 为无 mask，``3`` 为右下三角 sparse mask。
          默认值： ``0``。
        - **cmp_ratio** (int，可选) - k 压缩率，范围 ``[1, 128]``。默认值： ``1``。

    返回：
        Tensor，int32 的 ``metadata``，元素数与实际安装的 CANN 原生产物一致
        （9.2.0/9.2.1 为 ``(1024,)``，9.3.0 发布线为 ``(2048,)``）；其中仅内核写入的
        前缀元素（分别为 ``864`` 和 ``1280`` 个）
        是确定性调度数据，其后元素内容未定义。

    异常：
        - **TypeError** - 描述符不是 Tensor、布局不是 str，或标量参数无法转换为整数。
        - **ValueError** - 布局不在原生契约内，或描述符不是 1 维。
        - **RuntimeError** - 原生算子不可用，或原生调用拒绝了输入规格。

    支持平台：
        ``Ascend``
