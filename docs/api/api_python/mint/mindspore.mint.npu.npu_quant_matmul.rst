mindspore.mint.npu.npu_quant_matmul
===================================

.. py:function:: mindspore.mint.npu.npu_quant_matmul(x1, x2, scale, *, offset=None, pertoken_scale=None, bias=None, output_dtype=None, x1_dtype=None, x2_dtype=None, pertoken_scale_dtype=None, scale_dtype=None, group_sizes=None, y_scale=None)

    执行量化矩阵乘法，并按配置应用缩放因子、偏移和偏置。

    .. note::
        在Ascend PyNative模式下用于推理。输入格式、缩放因子类型与输出类型的组合受芯片及CANN版本限制。
        Ascend 950还支持FP8和MX量化。使用uint8存储打包的FP4 E2M1数据时，指定类型编号296。
        当FP8 E4M3FN与沿N轴打包的FP4 E2M1权重相乘时，`x1` 需为原生float8_e4m3fn张量，
        `x2` 需使用uint8存储。此时不支持给字节张量指定 `x1_dtype=292` 。
        打包的有符号int4数据每8个值存为一个int32。

    参数：
        - **x1** (Tensor) - 左矩阵，逻辑形状为 :math:`(*, M, K)` ，前导维为批次维。
        - **x2** (Tensor) - 右矩阵，逻辑形状为 :math:`(*, K, N)` ，支持稠密权重和FRACTAL_NZ权重。
        - **scale** (Tensor) - 右矩阵的缩放因子。int8输入可以使用浮点缩放因子或预先计算的int64量化参数。

    关键字参数：
        - **offset** (Tensor，可选) - 量化偏移。在整数A8W4模式下用作输出偏移。默认值为 ``None`` 。
        - **pertoken_scale** (Tensor，可选) - 左矩阵的缩放因子，例如每行一个浮点数。默认值为 ``None`` 。
        - **bias** (Tensor，可选) - 沿输出列添加的偏置。默认值为 ``None`` 。
        - **output_dtype** (Union[mindspore.dtype, int]，可选) - 输出类型或对应编号。默认值为 ``None`` ，表示int8。
        - **x1_dtype** (Union[mindspore.dtype, int]，可选) - `x1` 的逻辑类型。默认值为 ``None`` 。
        - **x2_dtype** (Union[mindspore.dtype, int]，可选) - `x2` 的逻辑类型。默认值为 ``None`` 。
        - **pertoken_scale_dtype** (Union[mindspore.dtype, int]，可选) - `pertoken_scale` 的逻辑类型。MX缩放因子的字节数据使用float8_e8m0fnu或293。默认值为 ``None`` 。
        - **scale_dtype** (Union[mindspore.dtype, int]，可选) - `scale` 的逻辑类型。默认值为 ``None`` 。
        - **group_sizes** (Union[tuple[int], list[int]]，可选) - M、N、K三个维度的分组大小，每项范围为[0, 65535]。空序列表示使用默认分组。默认值为 ``None`` 。
        - **y_scale** (Tensor，可选) - 适用的混合精度模式下额外的输出缩放因子。默认值为 ``None`` 。

    返回：
        Tensor，批次广播与解包后逻辑形状为 :math:`(*, M, N)` ，常用输出类型为int8、float16、bfloat16和int32。输出不与输入共享存储。

    异常：
        - **RuntimeError** - 批次维无法广播，或非空的 `group_sizes` 长度或取值不合法。
        - **RuntimeError** - FP8与沿N轴打包的FP4权重相乘时，输入张量的存储类型不符合要求。
