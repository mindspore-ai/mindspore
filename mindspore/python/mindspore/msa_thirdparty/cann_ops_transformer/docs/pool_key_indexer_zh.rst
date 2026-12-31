cann_ops_transformer.pool_key_indexer
=====================================

.. py:function:: cann_ops_transformer.pool_key_indexer(query, pool_key, weights, pool_tail_k, *, actual_seq_q=None, actual_seq_k=None, block_table=None, q_descale=None, k_descale=None, layout_q="BSND", layout_k="BSND", topk=2048, pool_size=16, mask_mode=3, quant_mode=-1, return_value=False)

    为每个查询位置选择得分最高的池，将其展开为 token 索引，再追加尾部不满一个池的有效 token。
    此接口用于 Ascend PyNative 推理，需要 CANN 组件提供 ``aclnnPoolKeyIndexer``。
    长度张量都位于 CPU 时使用主机数组，任一位于 NPU 时使用设备张量。
    在设备上传入长度时，调用者应保证尾部数量及各序列长度有效。

    参数：
        - **query** (Tensor) - 查询向量。形状为 ``(B, S, N, 128)`` 或 ``(T, N, 128)``。
        - **pool_key** (Tensor) - 池化后的键，与查询类型相同，键头数为 1。分页时仅第 0 维允许非连续。
        - **weights** (Tensor) - 查询头权重，形状为去掉 ``query`` 最后一维后的形状。
        - **pool_tail_k** (Tensor) - 每个样本的尾部 token 数，范围为 ``[0, pool_size)``。

    关键字参数：
        - **actual_seq_q** (Tensor，可选) - TND 查询必传的累积序列长度。默认值为 ``None``。
        - **actual_seq_k** (Tensor，可选) - TND 键必传的累积长度或分页键必传的有效长度。默认值为 ``None``。
        - **block_table** (Tensor，可选) - PA_BBND 布局下必传的 int32 块表。默认值为 ``None``。
        - **q_descale** (Tensor，可选) - 量化时查询和键使用 float8_e4m3fn。FP8 系数为去掉查询末维的 float32 张量，
          MXFP8 系数在该形状后追加 ``(2, 2)`` 并使用 float8_e8m0fnu。默认值为 ``None``。
        - **k_descale** (Tensor，可选) - 池化键的反量化系数，按键的形状使用与查询相同的规则。默认值为 ``None``。
        - **layout_q** (str，可选) - 查询布局，可选 ``"BSND"`` 和 ``"TND"``。默认值为 ``"BSND"``。
        - **layout_k** (str，可选) - 键布局，可选 ``"BSND"``、``"TND"`` 和 ``"PA_BBND"``。默认值为 ``"BSND"``。
        - **topk** (int，可选) - 从完整池中选出的 token 总数。默认值为 ``2048``。
        - **pool_size** (int，可选) - 每个池的 token 数，应能整除 ``topk``。默认值为 ``16``。
        - **mask_mode** (int，可选) - ``0`` 表示无掩码，``3`` 表示右下对齐的因果掩码。默认值为 ``3``。
        - **quant_mode** (int，可选) - ``-1`` 表示 float16 或 bfloat16 非量化输入。Ascend 950 支持 ``0`` 表示 FP8，``1`` 表示 MXFP8。默认值为 ``-1``。
        - **return_value** (bool，可选) - 是否返回所选池的得分。默认值为 ``False``。

    返回：
        两个 Tensor 组成的元组。索引为 int32，得分为 float32。前导维度为 ``(B, S)`` 或 ``(T,)``，
        末维分别为 ``topk + pool_size - 1`` 和 ``topk // pool_size``。
        当 ``return_value=False`` 时，得分张量的形状为 ``(0,)``。

    异常：
        - **RuntimeError** - 必选张量为空、池大小无效、量化系数不符合要求或原生接口不可用。

    支持平台：
        ``Ascend``
