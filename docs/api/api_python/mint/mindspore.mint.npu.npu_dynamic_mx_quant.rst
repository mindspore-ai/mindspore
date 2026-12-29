mindspore.mint.npu.npu_dynamic_mx_quant
=======================================

.. py:function:: mindspore.mint.npu.npu_dynamic_mx_quant(input, *, axis=-1, round_mode="rint", dst_type=296, block_size=32, scale_alg=0, dst_type_max=0.0, max_low_bound=0.0)

    沿指定轴分块进行动态微缩放（MX）量化。每块共用一个以2为底的幂次缩放因子，两个连续的缩放因子成对存储。
    该接口仅支持Ascend 950DT的PyNative前向计算。
    仅当CANN提供 ``aclnnDynamicMxQuantV3`` 时， `max_low_bound` 才生效。
    ``aclnnDynamicMxQuantV2`` 忽略 `max_low_bound` ， ``aclnnDynamicMxQuant`` 还会忽略 `dst_type_max` 。

    .. versionadded:: 3.0

    参数：
        - **input** (Tensor) - 维数为1至7的float16、bfloat16或float32张量。FP4量化要求末维为偶数。

    关键字参数：
        - **axis** (int，可选) - 量化轴，取值范围为 :math:`[-D, D)` ，其中 `D` 为输入维数。默认值为 ``-1`` 。
        - **round_mode** (str，可选) - 舍入方式。FP8使用 ``"rint"`` ，FP4还支持 ``"floor"`` 和 ``"round"`` 。默认值为 ``"rint"`` 。
        - **dst_type** (Union[int, mindspore.dtype]，可选) - 目标类型。296和297分别表示FP4 E2M1和E1M2，23或291表示FP8 E5M2，24或292表示FP8 E4M3FN。也接受对应的MindSpore FP8数据类型。默认值为 ``296`` 。
        - **block_size** (int，可选) - 每块元素个数，须为[32, 1024]内32的倍数。float32或算法2仅支持32。float32输入在量化轴上至少有32个元素。默认值为 ``32`` 。
        - **scale_alg** (Union[int, None]，可选) - 缩放算法。0表示按指数缩放，1表示按FP8最大值缩放，2表示按FP4 E2M1最大值缩放。传入 ``None`` 时按指数缩放。默认值为 ``0`` 。
        - **dst_type_max** (float，可选) - 算法2下，可指定[6, 12]内的FP4 E2M1最大值。0表示使用类型最大值。默认值为 ``0.0`` 。
        - **max_low_bound** (float，可选) - 块内最大绝对值的非负下界。仅当 `scale_alg` 为1时可设为非零。默认值为 ``0.0`` 。

    返回：
        包含两个张量的元组。

        - **y** - FP8量化结果与输入形状相同。FP4将两个数打包为一个uint8元素，末维大小减半。
        - **mxscale** - 以uint8存储的E8M0缩放因子，末尾增加大小为2的维度。量化轴长度为 `L` 且每块有 `B` 个元素时，量化轴大小变为 :math:`\lceil L/(2B) \rceil` ，其余维度不变。

    异常：
        - **RuntimeError** - 量化轴或块大小不合法、FP4量化的输入末维为奇数，或不支持指定的目标类型。
