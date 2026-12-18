mindspore.mint.npu.npu_moe_token_permute
========================================

.. py:function:: mindspore.mint.npu.npu_moe_token_permute(tokens, indices, num_out_tokens=None, padded_mode=False)

    根据专家索引对输入的token进行排序和展开，并返回恢复原始顺序所需的排列索引。

    当 `padded_mode` 为 ``False`` 时，`indices` 的形状为 :math:`(num\_tokens,)` 或
    :math:`(num\_tokens, topk)`。算子按专家ID对展平后的索引进行稳定排序，每个token会按其
    选择的专家重复出现。返回的 `sorted_indices` 是排序排列的逆排列：对于第 :math:`i` 个
    原始token槽位，``sorted_indices[i]`` 表示其在排序结果中的位置。

    .. versionadded:: 3.0

    .. note::
        支持Ascend A2和Ascend 950训练产品的PyNative模式。
        支持 `tokens` 的一阶求导，不支持高阶求导。不支持 `padded_mode=True`。

    参数：
        - **tokens** (Tensor) - 输入token，数据类型为float16、bfloat16或float32；Ascend 950
          还支持int8，其他Ascend产品会拒绝int8。shape为 :math:`(num\_tokens, hidden\_size)`。
        - **indices** (Tensor) - 专家索引，数据类型为int32或int64。shape为
          :math:`(num\_tokens,)` 或 :math:`(num\_tokens, topk)`。当为一维时，`topk` 视为1。
        - **num_out_tokens** (int，可选) - 需要保留的排序后token数量。``None`` 或 ``0``
          表示保留全部 :math:`num\_tokens \times topk` 个token；正数表示最多保留该数量；
          负数表示保留 :math:`num\_tokens \times topk + num\_out\_tokens` 个token。
          默认值：``None``。
        - **padded_mode** (bool，可选) - `indices` 是否为填充模式数据。当前仅支持 ``False``。
          默认值：``False``。

    返回：
        tuple (Tensor)，包含两个Tensor。

        - **permuted_tokens** (Tensor) - 排序后的token，数据类型与 `tokens` 相同，shape为
          :math:`(actual\_num\_out\_tokens, hidden\_size)`。
        - **sorted_indices** (Tensor) - int32类型的排列索引，长度为展平后的原始索引总数，
          表示每个原始token槽位在排序结果中的位置。

    异常：
        - **TypeError** - `tokens` 或 `indices` 不是Tensor。
        - **TypeError** - `tokens` 的数据类型不受支持，或在非Ascend 950产品上使用int8。
        - **TypeError** - `indices` 的数据类型不是int32或int64。
        - **TypeError** - `num_out_tokens` 不是int，或者 `padded_mode` 不是bool。
        - **ValueError** - `tokens` 不是二维，或者 `indices` 不是一维或二维。
        - **ValueError** - `padded_mode` 为 ``True``。
        - **ValueError** - `num_out_tokens` 导致输出大小为负数。
