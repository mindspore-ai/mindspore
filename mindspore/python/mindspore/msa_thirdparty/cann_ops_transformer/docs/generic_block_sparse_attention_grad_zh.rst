cann_ops_transformer.generic_block_sparse_attention_grad
========================================================

.. py:function:: cann_ops_transformer.generic_block_sparse_attention_grad(q, k, v, dout, attn_out, softmax_lse, sparse_block_idx, sparse_block_count, block_shape, *, metadata=None, attn_mask=None, cu_seqlens_q=None, cu_seqlens_kv=None, seqused_q=None, seqused_kv=None, layout_q="TND", layout_kv="TND", layout_sparse_pattern=1, softmax_scale=1.0, mask_mode=1, softmax_precision=0, win_left=-1, win_right=-1, residual_block_mode=0, is_consistent_topk=False)

    通用块稀疏注意力（GenericBlockSparseAttention）反向算子，输出 query、key、value 的一阶梯度。
    这是 ``generic_block_sparse_attention`` 的裸反向入口：适配层 autograd 规则只在前向保存的
    配置满足原生反向契约时才会触达本算子；否则 autograd 反向逐项诊断并拒绝。手工执行反向时
    直接以符合反向契约的输入调用本算子。

    .. note::
        仅支持 Ascend PyNative 裸反向执行；本梯度算子自身没有 autograd 规则，不含高阶梯度。
        裸反向的前置条件（原生反向契约）：稀疏表示须为 pattern ``0``（QSA，保留 batch 维的
        四维索引 ``[B, num_kv_heads, max_q_block_count, max_kv_block_count]`` 与三维计数）或
        pattern ``1``（需配套 GradMetadata 调度算子，本桥接未暴露）；pattern ``0`` 路径下
        ``metadata`` 与 ``attn_mask`` 须为 ``None``、``residual_block_mode`` 须为 ``1``、
        ``mask_mode`` 取 ``0`` 或 ``1``；Q、KV 须使用相同稠密 layout（``TND``/``BSND``/
        ``BNSD``）；``softmax_precision`` 须为 ``0``；``softmax_lse`` 须为非空 FLOAT32 张量。
        关键字参数须与传入张量的配置一致，契约一致性由原生算子校验。
        当前正向内核接受的配置（pattern ``4`` 索引、分页 KV、precision ``1``）无法产生上述
        反向契约所需的数据，因此通过自动求导入口做训练不可用；``softmax_lse`` 的梯度在两条
        路径下均不支持。
        芯片支持范围与正向算子一致：按上游产品支持表，Ascend 950PR/950DT 系列、Atlas A3 与
        Atlas A2 系列支持本算子。
        原生算子随 CANN 内置 ops-transformer 组件提供；仅有 Python 包装 wheel 不提供该内核。
        共享 MSAdapter 桥接库随 MindSpore 预编译，首次调用时加载，不执行 JIT。

    参数：
        - **q** (Tensor) - 被求导注意力的 Query，float16 或 bfloat16；``layout_q`` 与
          ``layout_kv`` 须为相同稠密 layout（``TND``/``BSND``/``BNSD``）。
        - **k** (Tensor) - Key，layout 家族与 ``q`` 相同。
        - **v** (Tensor) - Value，shape 跟随 ``k``。
        - **dout** (Tensor) - 注意力输出的上游梯度，shape 与 ``q`` 的输出一致。
        - **attn_out** (Tensor) - 正向注意力输出，反向内部归约所需。
        - **softmax_lse** (Tensor) - 正向 log-sum-exp 张量；反向契约要求非空 FLOAT32。
        - **sparse_block_idx** (Tensor) - int32 反向契约的批量稀疏块索引：
          ``layout_sparse_pattern=0`` 时 shape 为
          ``[B, num_kv_heads, max_q_block_count, max_kv_block_count]``。
        - **sparse_block_count** (Tensor) - int32 稀疏块计数，``layout_sparse_pattern=0``
          时 shape 为 ``[B, num_kv_heads, max_q_block_count]``。
        - **block_shape** (sequence[int]) - 稀疏块大小 ``[block_x, block_y]``。

    关键字参数：
        - **metadata** (Tensor，可选) - 调度元数据；pattern ``0`` 反向契约要求 ``None``。
          默认值：``None``。
        - **attn_mask** (Tensor，可选) - 额外掩码；pattern ``0`` 反向契约要求 ``None``。
          默认值：``None``。
        - **cu_seqlens_q** (Tensor，可选) - int64 ``[B+1]`` 累计 query 长度，``TND`` 必传。
          默认值：``None``。
        - **cu_seqlens_kv** (Tensor，可选) - int64 ``[B+1]`` 累计 KV 长度，KV 为 ``TND``
          时必传。默认值：``None``。
        - **seqused_q** (Tensor，可选) - int32 ``[B]`` 实际 query 长度。默认值：``None``。
        - **seqused_kv** (Tensor，可选) - int32 ``[B]`` 实际 KV 长度。默认值：``None``。
        - **layout_q** (str，可选) - query layout。默认值：``"TND"``。
        - **layout_kv** (str，可选) - KV layout，须与 ``layout_q`` 相同。默认值：``"TND"``。
        - **layout_sparse_pattern** (int，可选) - 传入稀疏张量的排布选择器：反向契约接受
          ``0``（QSA，批量索引，配合 ``residual_block_mode=1``）或 ``1``（需配套
          GradMetadata，本桥接未暴露）。默认值：``1``。
        - **softmax_scale** (float，可选) - 正向注意力缩放系数。默认值：``1.0``。
        - **mask_mode** (int，可选) - 正向掩码模式，pattern ``0`` 路径取 ``0`` 或 ``1``。
          默认值：``1``（causal）。
        - **softmax_precision** (int，可选) - 正向 softmax 精度；反向契约要求 ``0``。
          默认值：``0``。
        - **win_left** (int，可选) - 正向窗口左边界。默认值：``-1``。
        - **win_right** (int，可选) - 正向窗口右边界。默认值：``-1``。
        - **residual_block_mode** (int，可选) - 尾块模式；pattern ``0`` 反向契约要求 ``1``。
          默认值：``0``。
        - **is_consistent_topk** (bool，可选) - 正向 top-k 一致性标志。默认值：``False``。

    返回：
        tuple[Tensor, Tensor, Tensor]，依次为 ``q``、``k``、``v`` 的梯度，shape 与 dtype 均跟随
        各自的正向输入。

    异常：
        - **TypeError** - 非 Tensor 传入了要求 Tensor（或 ``None``）的形参。
        - **ValueError** - ``block_shape`` 非法。
        - **RuntimeError** - 共享桥接库或已安装 CANN 原生算子不可用，或原生算子拒绝输入，
          包括芯片相关约束与反向契约门控。

    支持平台：
        ``Ascend``

    样例：

    >>> import numpy as np
    >>> import mindspore as ms
    >>> import msadapter as torch
    >>> from cann_ops_transformer import generic_block_sparse_attention_grad
    >>> ms.set_context(mode=ms.PYNATIVE_MODE)
    >>> ms.set_device("Ascend", 0)
    >>> t_q, n, d, j = 32, 1, 64, 8
    >>> cu = torch.tensor(np.array([0, t_q], dtype=np.int64))
    >>> q = torch.randn((t_q, n, d), dtype=torch.float16)
    >>> k = torch.randn((t_q, n, d), dtype=torch.float16)
    >>> v = torch.randn((t_q, n, d), dtype=torch.float16)
    >>> dout = torch.randn((t_q, n, d), dtype=torch.float16)
    >>> attn_out = torch.randn((t_q, n, d), dtype=torch.float16)
    >>> lse = torch.randn((t_q, n, 1), dtype=torch.float32)
    >>> idx = torch.zeros((1, n, t_q, j), dtype=torch.int32)
    >>> cnt = torch.full((1, n, t_q), j, dtype=torch.int32)
    >>> dq, dk, dv = generic_block_sparse_attention_grad(
    ...     q, k, v, dout, attn_out, lse, idx, cnt, [1, 16],
    ...     cu_seqlens_q=cu, layout_q="TND", layout_kv="TND",
    ...     layout_sparse_pattern=0, softmax_scale=d ** -0.5, mask_mode=1,
    ...     softmax_precision=0, residual_block_mode=1)
    >>> print(tuple(dq.shape), tuple(dk.shape), tuple(dv.shape))
    (32, 1, 64) (32, 1, 64) (32, 1, 64)
