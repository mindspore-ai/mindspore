mindspore.mint.npu.npu_dynamic_mx_quant_with_dual_axis
======================================================

.. py:function:: mindspore.mint.npu.npu_dynamic_mx_quant_with_dual_axis(input, *, round_mode="rint", dst_type=296, scale_alg=0, dst_type_max=0.0)

    沿 `input` 的最后两维分别进行微缩放（MX）量化。每32个元素共用一个以2为底的幂次缩放因子，两个连续的缩放因子成对存储。
    该接口仅支持Ascend 950DT的PyNative前向计算。

    .. versionadded:: 3.0

    参数：
        - **input** (Tensor) - 形状为 :math:`(*, M, N)` 的float16或bfloat16张量。FP4量化要求 `N` 为偶数。

    关键字参数：
        - **round_mode** (str，可选) - 舍入方式。FP8使用 ``"rint"`` ，FP4还支持 ``"floor"`` 和 ``"round"`` 。默认值为 ``"rint"`` 。
        - **dst_type** (Union[int, mindspore.dtype]，可选) - 目标类型。296和297分别表示FP4 E2M1和E1M2，23或291表示FP8 E5M2，24或292表示FP8 E4M3FN。也接受对应的MindSpore FP8数据类型。默认值为 ``296`` 。
        - **scale_alg** (int，可选) - 缩放算法。0表示按指数缩放，1表示按FP8最大值缩放，2表示按FP4 E2M1最大值缩放。默认值为 ``0`` 。
        - **dst_type_max** (Union[float, None]，可选) - 当 `scale_alg` 为2时，可指定[6, 12]内的最大值。0或 ``None`` 表示使用类型最大值。默认值为 ``0.0`` 。

    返回：
        包含四个张量的元组。

        - **y1** - 沿最后一维量化的结果。FP8保持输入形状，FP4将两个数打包为一个uint8元素，形状为 :math:`(*, M, N/2)` 。
        - **mxscale1** - 以uint8存储的E8M0缩放因子，形状为 :math:`(*, M, \lceil N/64 \rceil, 2)` 。
        - **y2** - 沿倒数第二维量化的结果，形状和数据类型与 `y1` 相同。
        - **mxscale2** - 以uint8存储的E8M0缩放因子，形状为 :math:`(*, \lceil M/64 \rceil, N, 2)` 。

    异常：
        - **RuntimeError** - 输入维数小于2、FP4量化的输入末维为奇数，或不支持指定的目标类型。
