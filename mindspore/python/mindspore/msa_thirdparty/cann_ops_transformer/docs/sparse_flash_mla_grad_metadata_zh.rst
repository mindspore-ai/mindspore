cann_ops_transformer.sparse_flash_mla_grad_metadata
====================================================

.. py:function:: cann_ops_transformer.sparse_flash_mla_grad_metadata(num_heads_q, num_heads_kv, head_dim, *, cu_seqlens_q=None, cu_seqlens_ori_kv=None, cu_seqlens_cmp_kv=None, seqused_q=None, seqused_ori_kv=None, seqused_cmp_kv=None, cmp_residual_kv=None, ori_topk_length=None, cmp_topk_length=None, batch_size=None, max_seqlen_q=None, max_seqlen_ori_kv=None, max_seqlen_cmp_kv=None, ori_topk=None, cmp_topk=None, cmp_ratio=None, ori_mask_mode=None, cmp_mask_mode=None, ori_win_left=None, ori_win_right=None, layout_q=None, layout_kv=None, has_ori_kv=None, has_cmp_kv=None)

    稀疏 MLA 反向调度元数据预计算（SparseFlashMlaGradMetadata）规划器：在设备上生成反向算子
    消费的固定容量 int32 调度（``[1024]``），与 :func:`cann_ops_transformer.sparse_flash_mla`
    的前向规划器镜像配对。通过 :func:`cann_ops_transformer.sparse_flash_mla_grad` 的
    ``metadata`` 参数传入即构成文档化的配对工作流。

    .. note::
        仅支持 Ascend PyNative 执行；本规划器无 autograd 规则。所有反向场景属性必须逐字重复，
        才能保证调度与消费它的反向调用匹配。上游桥接把本规划器限定在 Ascend950 族（SoC 名含
        950/350/960）；本桥接将该门呈现为显式错误而非静默 ``None``。
        :func:`cann_ops_transformer.sparse_flash_mla` 的前向调度不能喂给反向算子（会静默全零），
        反向必须使用本规划器的调度。规划器要求 ``layout_q == layout_kv`` 且仅接受
        ``BSND``/``TND``：分页 ``PA_BBND`` 组合没有反向。原生算子随 CANN 内置 ops-transformer
        组件提供；共享 MSAdapter 桥接库随 MindSpore 预编译，首次调用时加载，不执行 JIT。

    参数：
        - **num_heads_q** (int) - query head 数 ``N1``。
        - **num_heads_kv** (int) - KV head 数 ``N2``。
        - **head_dim** (int) - 注意力头维度 ``D``。

    关键字参数：
        - **cu_seqlens_q** (Tensor，可选) - int32 ``[B+1]`` 累计 query 长度。默认值：``None``。
        - **cu_seqlens_ori_kv** (Tensor，可选) - int32 ``[B+1]`` 累计 ``ori_kv`` 长度（KV 为
          ``TND`` 时必传）。默认值：``None``。
        - **cu_seqlens_cmp_kv** (Tensor，可选) - int32 ``[B+1]`` 累计 ``cmp_kv`` 长度。
          默认值：``None``。
        - **seqused_q** (Tensor，可选) - int32 ``[B]`` 实际 query 长度。默认值：``None``。
        - **seqused_ori_kv** (Tensor，可选) - int32 ``[B]`` 实际 ``ori_kv`` 长度。
          默认值：``None``。
        - **seqused_cmp_kv** (Tensor，可选) - int32 ``[B]`` 实际压缩 KV 逻辑长度。
          默认值：``None``。
        - **cmp_residual_kv** (Tensor，可选) - int32 ``[B]`` 压缩残差。默认值：``None``。
        - **ori_topk_length** (Tensor，可选) - int32 有效稀疏项数（``ori_mask_mode=0`` 且
          ``ori_topk != 0`` 时必传）。默认值：``None``。
        - **cmp_topk_length** (Tensor，可选) - int32 CSA TopK 数。默认值：``None``。
        - **batch_size** (int，可选) - batch size，未知时为 ``0``。默认值：``None``。
        - **max_seqlen_q** (int，可选) - 最大 query 长度，未知时为 ``0``。默认值：``None``。
        - **max_seqlen_ori_kv** (int，可选) - 最大原始 KV 长度，未知时为 ``0``。
          默认值：``None``。
        - **max_seqlen_cmp_kv** (int，可选) - 最大压缩 KV 长度，未知时为 ``0``。
          默认值：``None``。
        - **ori_topk** (int，可选) - 稀疏 SWA TopK 数，未使用时为 ``0``。默认值：``None``。
        - **cmp_topk** (int，可选) - CSA TopK 数，未使用时为 ``0``。默认值：``None``。
        - **cmp_ratio** (int，可选) - 压缩比，未使用时为 ``1``。默认值：``None``。
        - **ori_mask_mode** (int，可选) - 配对反向调用的 ``ori_mask_mode``，未使用时为 ``0``。
          默认值：``None``。
        - **cmp_mask_mode** (int，可选) - 配对反向调用的 ``cmp_mask_mode``，未使用时为 ``0``。
          默认值：``None``。
        - **ori_win_left** (int，可选) - 配对反向调用的窗口左宽度，未使用时为 ``-1``。
          默认值：``None``。
        - **ori_win_right** (int，可选) - 配对反向调用的窗口右宽度，未使用时为 ``-1``。
          默认值：``None``。
        - **layout_q** (str，可选) - 配对反向调用的 query layout，未使用时为 ``"BSND"``。
          默认值：``None``。
        - **layout_kv** (str，可选) - 配对反向调用的 KV layout，未使用时为 ``"BSND"``。
          默认值：``None``。
        - **has_ori_kv** (bool，可选) - 配对的反向调用是否传入 ``ori_kv``。默认值：``None``
          （按 ``True`` 处理）。
        - **has_cmp_kv** (bool，可选) - 配对的反向调用是否传入 ``cmp_kv``。默认值：``None``
          （按 ``True`` 处理）。

    返回：
        Tensor，int32 ``[1024]`` 调度元数据（上游固定容量）。

    异常：
        - **TypeError** - 非 Tensor 传入了要求 Tensor（或 ``None``）的形参，或 layout 实参
          不是字符串。
        - **RuntimeError** - 共享桥接库或已安装 CANN 原生算子不可用，或 SoC 不在 Ascend950
          族内。

    支持平台：
        ``Ascend``

    样例：

    >>> import mindspore as ms
    >>> import msadapter as torch
    >>> from cann_ops_transformer import sparse_flash_mla_grad_metadata
    >>> ms.set_context(mode=ms.PYNATIVE_MODE)
    >>> ms.set_device("Ascend", 0)
    >>> b, s1, s2, n1, d = 1, 32, 64, 2, 512
    >>> schedule = sparse_flash_mla_grad_metadata(n1, 1, d, batch_size=b, max_seqlen_q=s1,
    ...     max_seqlen_ori_kv=s2, layout_q="BSND", layout_kv="BSND")
    >>> print(tuple(schedule.shape))
    (1024,)
