mindspore.mint.npu.npu_grouped_dynamic_mx_quant
===============================================

.. py:function:: mindspore.mint.npu.npu_grouped_dynamic_mx_quant(x, group_index, *, round_mode="rint", dst_type=23, blocksize=32, scale_alg=0, dst_type_max=0.0)

    先按行分组，再在每组内沿第0维进行微缩放（MX）量化。每块共用一个以2为底的幂次缩放因子，两个连续的缩放因子成对存储。
    该接口仅支持Ascend 950DT的PyNative前向计算。
    需要CANN提供 ``aclnnGroupedDynamicMxQuantV2`` 。仅提供旧版接口时，即使使用默认参数也无法调用。

    .. versionadded:: 3.0

    参数：
        - **x** (Tensor) - 形状为 :math:`(M, N)` 的float16或bfloat16矩阵。FP4量化要求 `N` 为偶数。
        - **group_index** (Tensor) - 由各组累计行数构成的非空int32或int64向量，长度为 `G` 。各元素非负且不递减，最后一项等于 `M` 。

    关键字参数：
        - **round_mode** (str，可选) - 舍入方式。FP8使用 ``"rint"`` ，FP4还支持 ``"floor"`` 和 ``"round"`` 。默认值为 ``"rint"`` 。
        - **dst_type** (Union[int, mindspore.dtype]，可选) - 目标类型。296和297分别表示FP4 E2M1和E1M2，23或291表示FP8 E5M2，24或292表示FP8 E4M3FN。也接受对应的MindSpore FP8数据类型。默认值为 ``23`` 。
        - **blocksize** (int，可选) - 每块元素个数，仅支持 ``32`` 。默认值为 ``32`` 。
        - **scale_alg** (int，可选) - 缩放算法。0表示按指数缩放，1表示按FP8最大值缩放，2表示按FP4 E2M1最大值缩放。默认值为 ``0`` 。
        - **dst_type_max** (Union[float, None]，可选) - 算法2下，可指定[6, 12]内的FP4 E2M1最大值。0或 ``None`` 表示使用类型最大值。默认值为 ``0.0`` 。

    返回：
        包含两个张量的元组。

        - **y** - FP8量化结果与输入形状相同。FP4将两个数打包为一个uint8元素，末维大小减半。
        - **mxscale** - 以uint8存储的E8M0缩放因子，形状为 :math:`(\lfloor M/64 \rfloor + G, N, 2)` 。

    异常：
        - **RuntimeError** - 输入维数或分组参数不合法、FP4量化的输入末维为奇数，或不支持指定的目标类型。
