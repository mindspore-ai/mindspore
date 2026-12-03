cann_ops_transformer.lightning_indexer
=====================================

.. py:function:: cann_ops_transformer.lightning_indexer(q, k, w, topk, *, cu_seqlens_q=None, cu_seqlens_k=None, seqused_q=None, seqused_k=None, cmp_residual_k=None, block_table=None, output_idx_offset=None, metadata=None, max_seqlen_q=-1, layout_q="BSND", layout_k="BSND", mask_mode=0, cmp_ratio=1, return_value=0)

    为每个 query token 返回 top-k 个 key 位置。相关性分数为
    :math:`(w \cdot [1]_{1 \times S_k}) \odot \mathrm{ReLU}(q k^{T})`，
    输出保留分数最高的 ``topk`` 个位置及对应数值。

    ``cann_ops_transformer.ops.lightning_indexer`` 是同一函数。

    仅接入 Ascend PyNative 前向。该阶段不注册自动求导规则，属推理接口。
    Atlas A2/A3 的冻结 tiling 允许不传 ``metadata``；Ascend 950 必须传入由
    ``cann_ops_transformer.lightning_indexer_metadata`` 生成的 int32 张量。
    其元素个数由已安装的原生提供方决定（tiling 的 metadata 长度校验和 CANN
    包装层中的 ``LI_METADATA_SIZE``），应使用该伴随算子实际返回的张量，不要写死长度。
    需要导出 ``aclnnLightningIndexerV2`` 的 CANN 组件库（``libopapi_transformer.so``、
    ``libopapi.so``）；仅安装 ``cann_ops_transformer`` Python wheel 不提供该 kernel。
    图模式（TorchAir）与 A5/ascend950 路径未在本轮验证。

    参数：
        - **q** (Tensor) - float16 或 bfloat16 查询。``layout_q='BSND'`` 为
          ``(B, S1, N1, D)``；``layout_q='TND'`` 为 ``(T1, N1, D)``。
        - **k** (Tensor) - 与 `q` 同类型的 key。BSND 为 ``(B, S2, N2, D)``，
          TND 为 ``(T2, N2, D)``，``layout_k='PA_BBND'`` 为
          ``(block_num, block_size, N2, D)``。
        - **w** (Tensor) - float32 权重，形状为 ``(B, S1, N1)`` 或 ``(T1, N1)``。
        - **topk** (int) - 每个 query token 保留的 key 位置数量。

    关键字参数：
        - **cu_seqlens_q** (Tensor，可选) - int32 的 query 长度前缀和，``layout_q='TND'`` 时必传。默认值：``None``。
        - **cu_seqlens_k** (Tensor，可选) - int32 的 key 长度前缀和，``layout_k='TND'`` 时必传。默认值：``None``。
        - **seqused_q** (Tensor，可选) - int32，每个 batch 的实际 query 长度。默认值：``None``。
        - **seqused_k** (Tensor，可选) - int32，每个 batch 的实际 key 长度。默认值：``None``。
        - **cmp_residual_k** (Tensor，可选) - int32，压缩 key 场景下每个 batch 的余数。默认值：``None``。
        - **block_table** (Tensor，可选) - int32，PageAttention 的 block 映射表。默认值：``None``。
        - **output_idx_offset** (Tensor，可选) - int32，加到输出索引上的偏移。默认值：``None``。
        - **metadata** (Tensor，可选) - int32，由 ``lightning_indexer_metadata`` 生成的调度信息。默认值：``None``。
        - **max_seqlen_q** (int，可选) - query 最大长度，``-1`` 表示任意长度。默认值：``-1``。
        - **layout_q** (str，可选) - ``"BSND"`` 或 ``"TND"``。默认值：``"BSND"``。
        - **layout_k** (str，可选) - ``"BSND"``、``"TND"`` 或 ``"PA_BBND"``。默认值：``"BSND"``。
        - **mask_mode** (int，可选) - ``0`` 表示无 mask，``3`` 表示 right-down causal。默认值：``0``。
        - **cmp_ratio** (int，可选) - key 压缩率，取值 ``[1, 128]``。默认值：``1``。
        - **return_value** (int，可选) - ``1`` 同时返回 values，``0`` 返回空的 float32 values。默认值：``0``。

    返回：
        二元组 (Tensor, Tensor)。``sparse_indices`` 为 int32，``sparse_values`` 为 float32；
        BSND 下形状为 ``(B, S1, N2, topk)``，TND 下为 ``(T1, N2, topk)``；
        ``return_value`` 为 ``0`` 时 ``sparse_values`` 为空张量。

    异常：
        - **ValueError** - layout 不支持，``layout_k`` 在非 ``PA_BBND`` 场景下与 ``layout_q`` 不一致，
          或 ``topk`` 不为正数。
        - **RuntimeError** - Tensor 未定义，或原生算子不可用、拒绝输入描述符。

    支持平台：
        ``Ascend``

    样例：

    .. code-block:: python

        import mindspore as ms
        import msadapter as torch
        from cann_ops_transformer.ops import lightning_indexer

        ms.set_context(mode=ms.PYNATIVE_MODE)
        ms.set_device("Ascend", 0)
        q = torch.zeros((2, 64, 16, 128), dtype=torch.float16)
        k = torch.zeros((2, 130, 1, 128), dtype=torch.float16)
        w = torch.zeros((2, 64, 16), dtype=torch.float32)
        indices, values = lightning_indexer(q, k, w, 32)
        print(indices.shape, values.shape)
        indices, values = lightning_indexer(q, k, w, 32, return_value=1)
        print(indices.shape, values.shape)
