cann_ops_transformer.sparse_flash_mla
====================================================

.. py:function:: cann_ops_transformer.sparse_flash_mla(q, *, ori_kv=None, cmp_kv=None, ori_sparse_indices=None, cmp_sparse_indices=None, ori_block_table=None, cmp_block_table=None, cu_seqlens_q=None, cu_seqlens_ori_kv=None, cu_seqlens_cmp_kv=None, seqused_q=None, seqused_ori_kv=None, seqused_cmp_kv=None, cmp_residual_kv=None, ori_topk_length=None, cmp_topk_length=None, sinks=None, metadata=None, softmax_scale=1.0, cmp_ratio=1, ori_mask_mode=0, cmp_mask_mode=0, ori_win_left=-1, ori_win_right=-1, layout_q="BSND", layout_kv="BSND", topk_value_mode=1, return_softmax_lse=False)

    共享 KV 稀疏 MLA 注意力（SparseFlashMla）正向算子：在 Key-Value 共享缓存上按场景计算带
    ``sinks`` 注意力汇点的稀疏缩放点积注意力，采用 Online-Softmax（Flash Attention V2）累加。
    支持 SWA（滑窗，仅 ``ori_kv``）、CSA（TopK 稀疏压缩 KV，``ori_kv`` + ``cmp_kv`` +
    ``cmp_sparse_indices``）与 HCA（稠密压缩 KV，``ori_kv`` + ``cmp_kv``）三类场景；
    ``metadata`` 来自 :func:`cann_ops_transformer.sparse_flash_mla_metadata`，上游契约要求
    每次注意力调用前先执行规划器。

    .. note::
        仅支持 Ascend PyNative 执行；输出附带一阶 autograd 规则（由
        ``sparse_flash_mla_grad`` 支持），梯度关闭或输入全部冻结时仅执行正向内核。梯度内核
        消费 :func:`cann_ops_transformer.sparse_flash_mla_grad_metadata` 的调度（前向调度会
        使梯度静默全零），autograd 规则自动以保存的前向场景重跑该规划器；显式传入的
        ``metadata`` 仅被注意力调用本身消费。梯度内核同时消费前向 LSE（``P = exp(qk - lse)``），
        因此 autograd 路径无论 ``return_softmax_lse`` 取值都会在内部物化真实 LSE——用户可见的
        LSE 契约不变，但把空占位直接喂给梯度算子会产生静默错误的梯度（已在实机验证）。
        不支持对返回的 ``softmax_lse`` 求梯度，亦不含图模式和高阶梯度。``BSND``/``PA_BBND``
        与 ``TND``/``PA_BBND`` 组合没有反向（梯度算子仅接受 ``BSND``/``TND`` KV 布局）。
        按上游产品支持表，Ascend 950PR/950DT、Ascend 960DT、Atlas A3 与 Atlas A2 系列支持本
        算子；``D=512``（nope 448 + RoPE 64）、``N2=1`` 与场景矩阵等芯片相关约束由原生算子
        裁决，本接口不做重复校验。原生算子随 CANN 内置 ops-transformer 组件提供；仅有
        Python 包装 wheel 不提供该内核。共享 MSAdapter 桥接库随 MindSpore 预编译，首次调用
        时加载，不执行 JIT。

    参数：
        - **q** (Tensor) - Query，float16 或 bfloat16，layout 支持 ``BSND`` ``[B, S1, N1, D]``
          与 ``TND`` ``[T1, N1, D]``；Ascend 950/960 上 ``D`` 为 512。

    关键字参数：
        - **ori_kv** (Tensor，可选) - 原始共享 KV 缓存，dtype 与 ``q`` 相同；支持 ``BSND``/
          ``TND`` 稠密存储或 ``PA_BBND`` 分页缓存，Ascend 950/960 上 ``N2`` 为 1。
          默认值：``None``。
        - **cmp_kv** (Tensor，可选) - 压缩共享 KV 缓存（CSA/HCA 场景）。默认值：``None``。
        - **ori_sparse_indices** (Tensor，可选) - int32 稀疏 SWA 场景指向 ``ori_kv`` 的 TopK
          索引，``-1`` 表示无效项。默认值：``None``。
        - **cmp_sparse_indices** (Tensor，可选) - int32 CSA 场景指向 ``cmp_kv`` 的 TopK 索引。
          默认值：``None``。
        - **ori_block_table** (Tensor，可选) - int32 ``ori_kv``（``PA_BBND``）分页页表。
          默认值：``None``。
        - **cmp_block_table** (Tensor，可选) - int32 ``cmp_kv``（``PA_BBND``）分页页表。
          默认值：``None``。
        - **cu_seqlens_q** (Tensor，可选) - int32 ``[B+1]`` 累计 query 长度（``TND``）。
          默认值：``None``。
        - **cu_seqlens_ori_kv** (Tensor，可选) - int32 ``[B+1]`` 累计 ``ori_kv`` 长度
          （KV 为 ``TND`` 时）。默认值：``None``。
        - **cu_seqlens_cmp_kv** (Tensor，可选) - int32 ``[B+1]`` 累计 ``cmp_kv`` 长度。
          默认值：``None``。
        - **seqused_q** (Tensor，可选) - int32 ``[B]`` 每 batch 实际 query 长度。
          默认值：``None``。
        - **seqused_ori_kv** (Tensor，可选) - int32 ``[B]`` 每 batch 实际 ``ori_kv`` 长度。
          默认值：``None``。
        - **seqused_cmp_kv** (Tensor，可选) - int32 ``[B]`` 每 batch 实际压缩 KV 逻辑长度。
          默认值：``None``。
        - **cmp_residual_kv** (Tensor，可选) - int32 ``[B]`` 压缩残差，恢复压缩前的 KV 长度
          （``cmp_mask_mode=3`` 且 ``cmp_ratio != 1`` 时必传）。默认值：``None``。
        - **ori_topk_length** (Tensor，可选) - int32 ``ori_sparse_indices`` 的逐 token 有效
          稀疏项数（稀疏 SWA）。默认值：``None``。
        - **cmp_topk_length** (Tensor，可选) - int32 ``cmp_mask_mode=0`` 时 CSA 的逐 token
          TopK 数。默认值：``None``。
        - **sinks** (Tensor，可选) - float32 ``[N1]`` 注意力汇点，作为每行 softmax 的初始
          最大值。默认值：``None``。
        - **metadata** (Tensor，可选) - int32 :func:`cann_ops_transformer.sparse_flash_mla_metadata`
          预生成的调度元数据。默认值：``None``。
        - **softmax_scale** (float，可选) - 注意力缩放系数，通常取 :math:`1/\sqrt{D}`。
          默认值：``1.0``。
        - **cmp_ratio** (int，可选) - ``cmp_kv`` 的压缩比，1-128。默认值：``1``。
        - **ori_mask_mode** (Union[int, OriMaskMode]，可选) - ``0`` 无掩码、``3``
          右下因果、``4`` band（滑窗）。默认值：``OriMaskMode.NO_MASK``。
        - **cmp_mask_mode** (Union[int, CmpMaskMode]，可选) - ``0`` 无掩码、``3`` 右下因果。
          默认值：``CmpMaskMode.NO_MASK``。
        - **ori_win_left** (int，可选) - ``ori_mask_mode=4`` 时可见窗口在因果边界左侧的额外
          token 数；``-1`` 表示无界。默认值：``-1``。
        - **ori_win_right** (int，可选) - ``ori_mask_mode=4`` 时可见窗口在因果边界右侧的额外
          token 数；``-1`` 表示无界。默认值：``-1``。
        - **layout_q** (str，可选) - ``"BSND"`` 或 ``"TND"``。默认值：``"BSND"``。
        - **layout_kv** (str，可选) - ``"BSND"``、``"TND"`` 或 ``"PA_BBND"``。
          默认值：``"BSND"``。
        - **topk_value_mode** (Union[int, TopkValueMode]，可选) - ``1`` 逻辑 token 索引、
          ``2`` 物理偏移（``PA_BBND``）。默认值：``TopkValueMode.LOGICAL_TOKEN``。
        - **return_softmax_lse** (bool，可选) - 是否同时返回 FP32 log-sum-exp；不返回时为空
          占位 Tensor（autograd 路径内部始终物化真实 LSE 供反向使用）。默认值：``False``。

    返回：
        tuple[Tensor, Tensor]，依次为注意力输出（shape、dtype 与 ``q`` 一致）与 FP32
        log-sum-exp。``return_softmax_lse=False`` 时 LSE 为空 Tensor；否则 ``BSND`` 为
        ``[B, N2, S1, N1/N2]``，``TND`` 为 ``[N2, T1, N1/N2]``。

    异常：
        - **TypeError** - 非 Tensor 传入了要求 Tensor（或 ``None``）的形参，或 layout 实参
          不是字符串。
        - **RuntimeError** - 共享桥接库或已安装 CANN 原生算子不可用，或原生算子拒绝芯片相关
          约束（layout 组合、``D``、head 数、场景矩阵、缺少规划器 metadata 等）。

    支持平台：
        ``Ascend``

    样例：

    >>> import mindspore as ms
    >>> import msadapter as torch
    >>> from cann_ops_transformer import sparse_flash_mla, sparse_flash_mla_metadata
    >>> ms.set_context(mode=ms.PYNATIVE_MODE)
    >>> ms.set_device("Ascend", 0)
    >>> b, s1, s2, n1, d = 1, 32, 64, 2, 512
    >>> q = torch.randn((b, s1, n1, d), dtype=torch.float16)
    >>> kv = torch.randn((b, s2, 1, d), dtype=torch.float16)
    >>> sinks = torch.randn((n1,), dtype=torch.float32)
    >>> metadata = sparse_flash_mla_metadata(n1, 1, d, batch_size=b, max_seqlen_q=s1,
    ...     max_seqlen_ori_kv=s2, layout_q="BSND", layout_kv="BSND")
    >>> attn, lse = sparse_flash_mla(q, ori_kv=kv, sinks=sinks, metadata=metadata,
    ...     ori_mask_mode=3, layout_q="BSND", layout_kv="BSND")
    >>> print(tuple(attn.shape))
    (1, 32, 2, 512)
