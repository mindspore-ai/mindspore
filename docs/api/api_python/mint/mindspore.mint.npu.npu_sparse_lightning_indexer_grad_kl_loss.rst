mindspore.mint.npu.npu_sparse_lightning_indexer_grad_kl_loss
============================================================

.. py:function:: mindspore.mint.npu.npu_sparse_lightning_indexer_grad_kl_loss(query, key, query_index, key_index, weights, sparse_indices, softmax_max, softmax_sum, scale_value, *, query_rope=None, key_rope=None, actual_seq_qlen=None, actual_seq_klen=None, layout='BSND', sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807, sinks=None)

    计算稀疏 Lightning Indexer 的三个梯度，并融合 KL 散度损失计算。

    对选中的 key，Indexer 分数为各头 query_index/key_index 点积经过 ReLU 后的加权和。
    目标分布由主 Attention 的 softmax 概率在头维度求和、在选中上下文维度归一化得到。
    返回 query_index、key_index、weights 的梯度和 KL 损失。

    .. versionadded:: 3.0

    .. note::
        支持 Ascend A2 和 Ascend 950 训练产品的 PyNative 模式。仅 Ascend 950 支持 `sinks`。
        本接口直接计算梯度，不支持对其输出继续自动求导。
        Ascend 950 配合 CANN 9.3.0-beta.1 时，两种旋转位置输入均为必填；
        虽然默认值为 ``None``，省略时会被后端拒绝。
        此后端要求 softmax_max 为 float32，低精度最大值会被拒绝。
        上述 A5 后端限制是已记录的行为差异，不表示与 PTA 完全等价。

        标量转换复用框架的 double 取值函数。当保存的原始 scale 绝对值不大于 double epsilon，
        或与 float32 主值的差不小于1e-6时，使用 float32 主值。

        以下形状中，B 为批大小，S1/S2 为 query/key 序列长度，N1/Ni 为主 Attention/Indexer 的 query 头数，
        K 为稀疏选择宽度。两类 key 头数均为1。N1 支持32、64、128，Ni 支持8、16、32、64。
        Ascend 950 额外支持 (N1, Ni)=(48, 24)。

    参数：
        - **query** (Tensor) - 主 Attention query，float16 或 bfloat16。BSND 形状为 (B,S1,N1,512)，TND 为 (T1,N1,512)。
        - **key** (Tensor) - 主 Attention key，类型与 `query` 相同。形状为 (B,S2,1,512) 或 (T2,1,512)。
        - **query_index** (Tensor) - Indexer query，类型与 `query` 相同。形状为 (B,S1,Ni,128) 或 (T1,Ni,128)。
        - **key_index** (Tensor) - Indexer key，类型与 `query` 相同。形状为 (B,S2,1,128) 或 (T2,1,128)。
        - **weights** (Tensor) - Indexer 头权重，类型与 `query` 相同或为 float32。形状为 (B,S1,Ni) 或 (T1,Ni)。
        - **sparse_indices** (Tensor) - 选中的 key 位置，int32。形状为 (B,S1,1,K) 或 (T1,1,K)，无效位置填充为-1。
        - **softmax_max** (Tensor) - 主 Attention softmax 最大值，float16、bfloat16 或 float32。形状为 (B,1,S1,N1) 或 (1,T1,N1)。
        - **softmax_sum** (Tensor) - 主 Attention softmax 求和结果，float32，形状与 `softmax_max` 相同。
          统计量应与 query、key、scale_value、选中的上下文及可选旋转位置输入一致。
        - **scale_value** (float) - 主 Attention query/key 分数的缩放系数。Python int 和 bool 转换为 float。

    关键字参数：
        - **query_rope** (Tensor，可选) - query 的旋转位置分量，类型与 `query` 相同，形状为 (B,S1,N1,64) 或 (T1,N1,64)。默认值： ``None`` 。
        - **key_rope** (Tensor，可选) - key 的旋转位置分量，类型与 `query` 相同，形状为 (B,S2,1,64) 或 (T2,1,64)。两种旋转位置输入应一起提供。默认值： ``None`` 。
        - **actual_seq_qlen** (Union[tuple[int], list[int]]，可选) - query 各序列的累计长度，TND 必填。默认值： ``None`` 。
        - **actual_seq_klen** (Union[tuple[int], list[int]]，可选) - key 各序列的累计长度，TND 必填。默认值： ``None`` 。
        - **layout** (str，可选) - 输入布局，支持 ``'BSND'`` 和 ``'TND'`` 。 ``None`` 表示 BSND。默认值： ``'BSND'`` 。
        - **sparse_mode** (int，可选) - 稀疏模式，仅支持3。 ``None`` 表示3。默认值： ``3`` 。
        - **pre_tokens** (int，可选) - Attention 窗口向前的 token 数， ``None`` 表示使用默认值。默认值： ``9223372036854775807`` 。
        - **next_tokens** (int，可选) - Attention 窗口向后的 token 数， ``None`` 表示使用默认值。默认值： ``9223372036854775807`` 。
        - **sinks** (Tensor，可选) - 连续的 float32 Attention sink，形状为 (N1,)。仅 Ascend 950 支持。默认值： ``None`` 。

    返回：
        由四个 Tensor 构成的 tuple，依次为：

        - **d_query_index**：形状和类型与 query_index 相同。
        - **d_key_index**：形状和类型与 key_index 相同。
        - **d_weights**：形状和类型与 weights 相同。
        - **loss**：KL 散度损失，float32，形状为 (1,)。

    异常：
        - **TypeError** - 输入类型或 Tensor 数据类型不受支持。
        - **ValueError** - query、key 或可选旋转输入的维数不是3或4，或 sinks 不是一维。

    支持平台：
        ``Ascend``

    示例：
        >>> import mindspore as ms
        >>> import numpy as np
        >>> from mindspore import Tensor, mint
        >>> ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
        >>> q = Tensor(np.zeros((1, 1, 32, 512)), ms.float16)
        >>> k = Tensor(np.zeros((1, 1, 1, 512)), ms.float16)
        >>> qi = Tensor(np.zeros((1, 1, 8, 128)), ms.float16)
        >>> ki = Tensor(np.zeros((1, 1, 1, 128)), ms.float16)
        >>> w = Tensor(np.ones((1, 1, 8)), ms.float32)
        >>> indices = np.full((1, 1, 1, 1024), -1, np.int32)
        >>> indices[..., 0] = 0
        >>> maxima = Tensor(np.zeros((1, 1, 1, 32)), ms.float32)
        >>> sums = Tensor(np.ones((1, 1, 1, 32)), ms.float32)
        >>> qr = Tensor(np.zeros((1, 1, 32, 64)), ms.float16)
        >>> kr = Tensor(np.zeros((1, 1, 1, 64)), ms.float16)
        >>> outputs = mint.npu.npu_sparse_lightning_indexer_grad_kl_loss(
        ...     q, k, qi, ki, w, Tensor(indices), maxima, sums, 512 ** -0.5,
        ...     query_rope=qr, key_rope=kr)
        >>> print([out.shape for out in outputs])
        [(1, 1, 8, 128), (1, 1, 1, 128), (1, 1, 8), (1,)]
