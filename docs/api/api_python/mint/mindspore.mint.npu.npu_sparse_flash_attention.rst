mindspore.mint.npu.npu_sparse_flash_attention
==============================================

.. py:function:: mindspore.mint.npu.npu_sparse_flash_attention(query, key, value, sparse_indices, scale_value, *, block_table=None, actual_seq_lengths_query=None, actual_seq_lengths_kv=None, query_rope=None, key_rope=None, sparse_block_size=1, layout_query="BSND", layout_kv="BSND", sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807, attention_mode=0, return_softmax_lse=False, sinks=None)

    计算 Ascend NPU 上的稀疏 flash attention。接口与固定版本的 ``torch_npu.npu_sparse_flash_attention`` 对齐。

    .. note::
        当前 ``sinks`` 还未接入内部实现，传入非 ``None`` 会明确报错；`value` 必须非 ``None``。

    参数：
        - **query** (Tensor) - 查询张量。
        - **key** (Tensor) - 键张量。
        - **value** (Tensor) - 值张量。
        - **sparse_indices** (Tensor) - 稀疏块索引。
        - **scale_value** (float) - 缩放系数。

    关键字参数：
        - **block_table** (Tensor，可选) - 分页 KV block table。默认值：``None``。
        - **actual_seq_lengths_query** (Tensor，可选) - query 序列长度。默认值：``None``。
        - **actual_seq_lengths_kv** (Tensor，可选) - key/value 序列长度。默认值：``None``。
        - **query_rope** (Tensor，可选) - query rope 部分。默认值：``None``。
        - **key_rope** (Tensor，可选) - key rope 部分。默认值：``None``。
        - **sparse_block_size** (int，可选) - 稀疏块大小。默认值：``1``。
        - **layout_query** (str，可选) - query 排布。默认值：``"BSND"``。
        - **layout_kv** (str，可选) - key/value 排布。默认值：``"BSND"``。
        - **sparse_mode** (int，可选) - 稀疏模式。默认值：``3``。
        - **pre_tokens** (int，可选) - 前向 token 数。默认值：``9223372036854775807``。
        - **next_tokens** (int，可选) - 后向 token 数。默认值：``9223372036854775807``。
        - **attention_mode** (int，可选) - attention 模式。默认值：``0``。
        - **return_softmax_lse** (bool，可选) - 是否返回 softmax LSE。默认值：``False``。
        - **sinks** (Tensor，可选) - attention sink，当前不支持，必须为 ``None``。默认值：``None``。

    返回：
        tuple[Tensor, Tensor, Tensor]，attention 输出、softmax max 和 softmax sum。

    异常：
        - **ValueError** - `value` 为 ``None`` 或 `sinks` 非 ``None``。

    支持平台：
        ``Ascend``
