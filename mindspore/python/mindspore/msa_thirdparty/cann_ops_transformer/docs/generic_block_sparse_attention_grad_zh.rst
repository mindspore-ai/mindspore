cann_ops_transformer.generic_block_sparse_attention_grad
========================================================

.. py:function:: cann_ops_transformer.generic_block_sparse_attention_grad(q, k, v, dout, attn_out, softmax_lse, sparse_block_idx, sparse_block_count, block_shape, *, metadata=None, attn_mask=None, cu_seqlens_q=None, cu_seqlens_kv=None, seqused_q=None, seqused_kv=None, layout_q="TND", layout_kv="TND", layout_sparse_pattern=1, softmax_scale=1.0, mask_mode=1, softmax_precision=0, win_left=-1, win_right=-1, residual_block_mode=0, is_consistent_topk=False)

    通用块稀疏注意力（GenericBlockSparseAttention）反向算子，输出 query、key、value 的一阶梯度。
    这是 ``generic_block_sparse_attention`` 的裸反向入口：适配层 autograd 规则会在反向时以前向
    保存的张量调用它；手工重放反向计算时才需要直接调用。

    .. note::
        仅支持 Ascend PyNative 裸反向执行；本梯度算子自身没有 autograd 规则，不含高阶梯度。
        所有关键字参数必须逐字重复正向调用使用的取值，配置一致性由原生算子校验。
        芯片支持范围与正向算子一致：按上游产品支持表，Ascend 950PR/950DT 系列、Atlas A3 与
        Atlas A2 系列支持本算子。
        原生算子随 CANN 内置 ops-transformer 组件提供；仅有 Python 包装 wheel 不提供该内核。
        共享 MSAdapter 桥接库随 MindSpore 预编译，首次调用时加载，不执行 JIT。

    参数：
        - **q** (Tensor) - 正向 Query，layout 与正向调用一致。
        - **k** (Tensor) - 正向 Key。
        - **v** (Tensor) - 正向 Value。
        - **dout** (Tensor) - 注意力输出的上游梯度，shape 与 ``q`` 的输出一致。
        - **attn_out** (Tensor) - 正向注意力输出，反向内部归约所需。
        - **softmax_lse** (Tensor) - 正向 log-sum-exp 张量（``return_softmax_lse=False`` 时为
          正向返回的空 Tensor）。
        - **sparse_block_idx** (Tensor) - int32 正向稀疏块索引。
        - **sparse_block_count** (Tensor) - int32 正向稀疏块计数。
        - **block_shape** (sequence[int]) - 正向稀疏块大小 ``[block_x, block_y]``。

    关键字参数：
        - **metadata** (Tensor，可选) - 正向调度元数据。默认值：``None``。
        - **attn_mask** (Tensor，可选) - 正向额外掩码。默认值：``None``。
        - **cu_seqlens_q** (Tensor，可选) - int32 ``[B+1]`` 累计 query 长度。默认值：``None``。
        - **cu_seqlens_kv** (Tensor，可选) - int32 ``[B+1]`` 累计 KV 长度。默认值：``None``。
        - **seqused_q** (Tensor，可选) - int32 ``[B]`` 实际 query 长度。默认值：``None``。
        - **seqused_kv** (Tensor，可选) - int32 ``[B]`` 实际 KV 长度。默认值：``None``。
        - **layout_q** (str，可选) - 正向 query layout。默认值：``"TND"``。
        - **layout_kv** (str，可选) - 正向 KV layout。默认值：``"TND"``。
        - **layout_sparse_pattern** (int，可选) - 正向稀疏张量排布选择器（须与正向一致，正向为
          ``4`` 时此处必须传 ``4``）。默认值：``1``。
        - **softmax_scale** (float，可选) - 正向注意力缩放系数。默认值：``1.0``。
        - **mask_mode** (int，可选) - 正向掩码模式。默认值：``1``（causal）。
        - **softmax_precision** (int，可选) - 正向 softmax 精度。默认值：``0``。
        - **win_left** (int，可选) - 正向窗口左边界。默认值：``-1``。
        - **win_right** (int，可选) - 正向窗口右边界。默认值：``-1``。
        - **residual_block_mode** (int，可选) - 正向尾块模式。默认值：``0``。
        - **is_consistent_topk** (bool，可选) - 正向 top-k 一致性标志。默认值：``False``。

    返回：
        tuple[Tensor, Tensor, Tensor]，依次为 ``q``、``k``、``v`` 的梯度，shape 与 dtype 均跟随
        各自的正向输入。

    异常：
        - **TypeError** - 非 Tensor 传入了要求 Tensor（或 ``None``）的形参。
        - **ValueError** - ``block_shape`` 非法。
        - **RuntimeError** - 共享桥接库或已安装 CANN 原生算子不可用，或原生算子拒绝输入，
          包括芯片相关约束。

    支持平台：
        ``Ascend``

    样例：

    >>> import numpy as np
    >>> import mindspore as ms
    >>> import msadapter as torch
    >>> from cann_ops_transformer import generic_block_sparse_attention, \
    ...     generic_block_sparse_attention_grad
    >>> ms.set_context(mode=ms.PYNATIVE_MODE)
    >>> ms.set_device("Ascend", 0)
    >>> t_q, n, d, j = 32, 2, 64, 4
    >>> cu = torch.tensor(np.array([0, t_q], dtype=np.int32))
    >>> q = torch.randn((t_q, n, d), dtype=torch.float16)
    >>> k = torch.randn((t_q, n, d), dtype=torch.float16)
    >>> v = torch.randn((t_q, n, d), dtype=torch.float16)
    >>> idx = torch.full((n, t_q, j), -1, dtype=torch.int32)
    >>> cnt = torch.zeros((n, t_q), dtype=torch.int32)
    >>> attn, lse = generic_block_sparse_attention(q, k, v, idx, cnt, [1, 16],
    ...     cu_seqlens_q=cu, cu_seqlens_kv=cu, layout_kv="TND",
    ...     softmax_scale=d ** -0.5, mask_mode=1)
    >>> dq, dk, dv = generic_block_sparse_attention_grad(
    ...     q, k, v, torch.ones_like(attn), attn, lse, idx, cnt, [1, 16],
    ...     cu_seqlens_q=cu, cu_seqlens_kv=cu, layout_kv="TND",
    ...     layout_sparse_pattern=4, softmax_scale=d ** -0.5, mask_mode=1)
    >>> print(tuple(dq.shape), tuple(dk.shape), tuple(dv.shape))
    (32, 2, 64) (32, 2, 64) (32, 2, 64)
