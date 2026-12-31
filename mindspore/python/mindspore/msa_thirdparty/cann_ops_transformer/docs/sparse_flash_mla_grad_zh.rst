cann_ops_transformer.sparse_flash_mla_grad
====================================================

.. py:function:: cann_ops_transformer.sparse_flash_mla_grad(q, dout, attn_out, softmax_lse, ori_kv=None, cmp_kv=None, ori_sparse_indices=None, cmp_sparse_indices=None, cu_seqlens_q=None, cu_seqlens_ori_kv=None, cu_seqlens_cmp_kv=None, seqused_q=None, seqused_ori_kv=None, seqused_cmp_kv=None, cmp_residual_kv=None, ori_topk_length=None, cmp_topk_length=None, sinks=None, metadata=None, softmax_scale=None, cmp_ratio=None, ori_mask_mode=0, cmp_mask_mode=0, ori_win_left=-1, ori_win_right=-1, layout_q="BSND", layout_kv="BSND")

    共享 KV 稀疏 MLA 注意力（SparseFlashMla）反向算子：按上游 golden 语义计算梯度，
    ``P = exp(qk·scale − lse)``、``dp = dO·V^T``（无 scale）、
    ``sgrad = P·(dp − Σ_d(dO·out))``、``dq = (sgrad·V)·scale``、
    ``dkv = (sgrad^T·q)·scale + P^T·dO``（第二项无 scale）、
    ``dsinks = −Σ_{token, k} P·dp·exp(sink − lse)``。

    .. note::
        仅支持 Ascend PyNative 原生反向执行；本梯度算子没有自己的 autograd 规则，也不含图模式
        和高阶梯度。所有关键字参数必须逐字重复前向调用时的取值，配置合法性由原生算子裁决。
        ``metadata`` 必须来自 :func:`cann_ops_transformer.sparse_flash_mla_grad_metadata`
        （反向规划器；前向规划器的调度会使梯度静默全零，已在实机验证）。``softmax_lse`` 必须是
        前向算子返回的真实 LSE（``P = exp(qk − lse)`` 直接消费它；``return_softmax_lse=False`` 时返回的空占位被拒绝——内核用空占位会静默算错 q 梯度，实测相对偏差约 38）。
        ``layout_kv`` 仅接受 ``BSND``/``TND``：分页 ``PA_BBND`` 缓存没有反向。
        按上游产品支持表，Ascend 950PR/950DT、Ascend 960DT、Atlas A3 与 Atlas A2 系列支持本
        算子。原生算子随 CANN 内置 ops-transformer 组件提供；共享 MSAdapter 桥接库随 MindSpore
        预编译，首次调用时加载，不执行 JIT。

    参数：
        - **q** (Tensor) - 前向 Query，float16 或 bfloat16，``BSND`` ``[B, S1, N1, D]`` 或
          ``TND`` ``[T1, N1, D]``。
        - **dout** (Tensor) - 注意力输出的梯度，shape 与 dtype 跟随 ``attn_out``。
        - **attn_out** (Tensor) - 前向算子返回的注意力输出。
        - **softmax_lse** (Tensor) - 前向算子返回的 FP32 log-sum-exp（``return_softmax_lse=True`` 时的第二输出；空占位被拒绝）。

    关键字参数：
        - **ori_kv** (Tensor，可选) - 前向的原始共享 KV 缓存（``BSND``/``TND``）。默认值：
          ``None``。
        - **cmp_kv** (Tensor，可选) - 前向的压缩共享 KV 缓存。默认值：``None``。
        - **ori_sparse_indices** (Tensor，可选) - 前向的 int32 稀疏 TopK 索引。默认值：``None``。
        - **cmp_sparse_indices** (Tensor，可选) - 前向的 int32 CSA TopK 索引。默认值：``None``。
        - **cu_seqlens_q** (Tensor，可选) - int32 ``[B+1]`` 累计 query 长度（``TND``）。
          默认值：``None``。
        - **cu_seqlens_ori_kv** (Tensor，可选) - int32 ``[B+1]`` 累计 ``ori_kv`` 长度。
          默认值：``None``。
        - **cu_seqlens_cmp_kv** (Tensor，可选) - int32 ``[B+1]`` 累计 ``cmp_kv`` 长度。
          默认值：``None``。
        - **seqused_q** (Tensor，可选) - int32 ``[B]`` 实际 query 长度。默认值：``None``。
        - **seqused_ori_kv** (Tensor，可选) - int32 ``[B]`` 实际 ``ori_kv`` 长度。
          默认值：``None``。
        - **seqused_cmp_kv** (Tensor，可选) - int32 ``[B]`` 实际压缩 KV 逻辑长度。
          默认值：``None``。
        - **cmp_residual_kv** (Tensor，可选) - int32 ``[B]`` 压缩残差（``cmp_mask_mode=3`` 且
          ``cmp_ratio != 1`` 时必传）。默认值：``None``。
        - **ori_topk_length** (Tensor，可选) - int32 有效稀疏项数。默认值：``None``。
        - **cmp_topk_length** (Tensor，可选) - int32 CSA TopK 数。默认值：``None``。
        - **sinks** (Tensor，可选) - 前向的 float32 ``[N1]`` 注意力汇点。默认值：``None``。
        - **metadata** (Tensor，可选) - int32
          :func:`cann_ops_transformer.sparse_flash_mla_grad_metadata` 生成的调度（反向规划器；
          前向规划器的调度会使梯度全零）。默认值：``None``。
        - **softmax_scale** (float，可选) - 前向注意力缩放系数；``None`` 时按
          ``head_dim = q.shape[-1]`` 解析为 :math:`1/\sqrt{D}`。默认值：``None``。
        - **cmp_ratio** (int，可选) - 前向压缩比；``None`` 解析为 ``1``。默认值：``None``。
        - **ori_mask_mode** (int，可选) - 前向的 ``ori_mask_mode``。默认值：``0``。
        - **cmp_mask_mode** (int，可选) - 前向的 ``cmp_mask_mode``。默认值：``0``。
        - **ori_win_left** (int，可选) - 前向的窗口左宽度。默认值：``-1``。
        - **ori_win_right** (int，可选) - 前向的窗口右宽度。默认值：``-1``。
        - **layout_q** (str，可选) - ``"BSND"`` 或 ``"TND"``。默认值：``"BSND"``。
        - **layout_kv** (str，可选) - ``"BSND"`` 或 ``"TND"``。默认值：``"BSND"``。

    返回：
        tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]，依次为 ``dq``（empty_like(q)）、
        ``dori_kv``、``dcmp_kv``、``dsinks``、``ori_softmax_l1_norm``、``cmp_softmax_l1_norm``。
        前向未传入的可选张量对应输出为 shape[0] 空占位；``ori_softmax_l1_norm`` 在存在
        ``ori_sparse_indices`` 时与其同形（``[B, S1, N2, K]``，``TND`` 布局下内核不产出，为空），
        ``cmp_softmax_l1_norm`` 在存在 ``cmp_sparse_indices`` 时与其同形。

    异常：
        - **TypeError** - 非 Tensor 传入了要求 Tensor（或 ``None``）的形参，或 layout 实参
          不是字符串。
        - **RuntimeError** - 共享桥接库或已安装 CANN 原生算子不可用，或原生算子拒绝芯片相关
          约束（layout 组合、场景矩阵等）。

    支持平台：
        ``Ascend``

    样例：

    >>> import mindspore as ms
    >>> import msadapter as torch
    >>> from cann_ops_transformer import sparse_flash_mla, sparse_flash_mla_metadata
    >>> from cann_ops_transformer import sparse_flash_mla_grad, sparse_flash_mla_grad_metadata
    >>> ms.set_context(mode=ms.PYNATIVE_MODE)
    >>> ms.set_device("Ascend", 0)
    >>> b, s1, s2, n1, d = 1, 32, 64, 2, 512
    >>> q = torch.randn((b, s1, n1, d), dtype=torch.float16)
    >>> kv = torch.randn((b, s2, 1, d), dtype=torch.float16)
    >>> sinks = torch.randn((n1,), dtype=torch.float32)
    >>> metadata = sparse_flash_mla_metadata(n1, 1, d, batch_size=b, max_seqlen_q=s1,
    ...     max_seqlen_ori_kv=s2, layout_q="BSND", layout_kv="BSND")
    >>> attn, lse = sparse_flash_mla(q, ori_kv=kv, sinks=sinks, metadata=metadata,
    ...     layout_q="BSND", layout_kv="BSND", return_softmax_lse=True)
    >>> schedule = sparse_flash_mla_grad_metadata(n1, 1, d, batch_size=b, max_seqlen_q=s1,
    ...     max_seqlen_ori_kv=s2, layout_q="BSND", layout_kv="BSND")
    >>> dq, dori_kv, dcmp_kv, dsinks, l1_ori, l1_cmp = sparse_flash_mla_grad(
    ...     q, torch.ones_like(attn), attn, lse, ori_kv=kv, sinks=sinks, metadata=schedule,
    ...     softmax_scale=1.0, layout_q="BSND", layout_kv="BSND")
    >>> print(tuple(dq.shape))
    (1, 32, 2, 512)
