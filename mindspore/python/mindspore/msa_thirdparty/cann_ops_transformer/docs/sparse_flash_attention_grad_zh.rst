cann_ops_transformer.sparse_flash_attention_grad
================================================

.. py:function:: cann_ops_transformer.sparse_flash_attention_grad(query, key, value, sparse_indices, d_out, out, softmax_max, softmax_sum, sinks=None, scale_value=1.0, sparse_block_size=1, *, query_rope=None, key_rope=None, actual_seq_qlen=None, actual_seq_kvlen=None, layout='BSND', sparse_mode=3, win_left=9223372036854775807, win_right=9223372036854775807, attention_mode=0)

    稀疏 FlashAttention 的反向计算。按 ``sparse_indices`` 选出 top-k 的 key/value
    分块，使用前向保存的 ``out``、``softmax_max`` 和 ``softmax_sum`` 计算
    ``dq``、``dk``、``dv``（MLA 场景另含 ``dq_rope``、``dk_rope``）。
    计算公式以上游 ``aclnnSparseFlashAttentionGradV2`` 为准。

    .. note::
        仅支持 Ascend PyNative 裸反向计算，无 autograd 规则，上游不支持图模式。
        需要导出 ``aclnnSparseFlashAttentionGradV2`` 的 CANN ops-transformer 原生库
        （``libopapi_transformer.so``）；仅安装 ``cann_ops_transformer`` Python 包装
        wheel 不提供该内核。共享 MSAdapter 桥接库随 MindSpore 预编译，首次调用时
        加载，不执行 JIT。
        ``out``/``softmax_max``/``softmax_sum`` 必须来自前向的真实计算结果；A2 上
        该反向是 MLA 内核（``D=512``、``Dr=64``），用任意占位缓存会得到不可复现的结果。
        A2 实测；A5 未实测。

    参数：
        - **query** (Tensor) - 前向 Query，float16 或 bfloat16，BSND 为
          :math:`(B, S1, N1, D)`，TND 为 :math:`(T1, N1, D)`，``D`` 仅支持 512。
        - **key** (Tensor) - 前向 Key，dtype 与 ``query`` 一致，BSND 为
          :math:`(B, S2, N2, D)`，TND 为 :math:`(T2, N2, D)`，``N2`` 仅支持 1。
        - **value** (Tensor) - 前向 Value，形状和 dtype 与 ``key`` 一致。传入
          ``None`` 时按 KV merge 处理，内部按 ``value=key`` 计算。
        - **sparse_indices** (Tensor) - top-k 索引，int32，BSND 为
          :math:`(B, S1, N2, K)`，TND 为 :math:`(T1, N2, K)`；
          ``K`` 取 1024、2048、3072、4096、5120、6144、7168、8192。
        - **d_out** (Tensor) - 前向输出梯度，形状和 dtype 与 ``query`` 一致。
        - **out** (Tensor) - 前向输出，形状和 dtype 与 ``query`` 一致。
        - **softmax_max** (Tensor) - 前向 softmax max，float32，BSND 为
          :math:`(B, N2, S1, G)`，TND 为 :math:`(N2, T1, G)`，``G = N1 / N2``。
        - **softmax_sum** (Tensor) - 前向 softmax sum，float32，形状同 ``softmax_max``。

    关键字参数：
        - **sinks** (Tensor，可选) - 可学习 OSS sink，float32，形状 :math:`(N1,)`；
          仅 Ascend950 支持，A2/A3 不支持。默认值： ``None``。
        - **scale_value** (float，可选) - 作用于 ``query @ key`` 的缩放系数。默认值： ``1.0``。
        - **sparse_block_size** (int，可选) - 选取块大小，A2/A3 取 ``{1, 8, 16, 32, 64}``，
          Ascend950 取 ``1``。默认值： ``1``。
        - **query_rope** (Tensor，可选) - MLA rope query，``Dr`` 仅支持 64，
          BSND 为 :math:`(B, S1, N1, Dr)`，TND 为 :math:`(T1, N1, Dr)`。默认值： ``None``。
        - **key_rope** (Tensor，可选) - MLA rope key，``Dr`` 仅支持 64，
          BSND 为 :math:`(B, S2, N2, Dr)`，TND 为 :math:`(T2, N2, Dr)`。默认值： ``None``。
        - **actual_seq_qlen** (Tensor，可选) - TND 布局下每个 batch 的有效 query token 数，
          int32，形状 :math:`(B,)`。默认值： ``None``。
        - **actual_seq_kvlen** (Tensor，可选) - TND 布局下每个 batch 的有效 key/value token 数，
          int32，形状 :math:`(B,)`。默认值： ``None``。
        - **layout** (str，可选) - ``"BSND"`` 或 ``"TND"``。默认值： ``"BSND"``。
        - **sparse_mode** (int，可选) - 稀疏掩码模式，``0``（无掩码）或 ``3``（右下三角）。默认值： ``3``。
        - **win_left** (int，可选) - 左滑窗起点。默认值： ``9223372036854775807``。
        - **win_right** (int，可选) - 右滑窗终点。默认值： ``9223372036854775807``。
        - **attention_mode** (int，可选) - 接口占位参数，上游桥接不透传。默认值： ``0``。

    返回：
        tuple[Tensor]，依次为 ``dq``、``dk``、``dv``、``dq_rope``、``dk_rope`` 和
        ``d_sinks``。未提供的可选输入对应返回形状为 ``[0]`` 的空占位；KV merge 时
        ``dv`` 为空，``dk`` 承载 ``dK + dV``。

    异常：
        - **TypeError** - 参数无法转换为所需原生类型。
        - **RuntimeError** - ``query`` 未定义、dtype/layout/sparse_block_size 非法，
          或共享桥接库、已安装的 CANN 算子不可用，或原生算子拒绝输入。

    支持平台：
        ``Ascend``
