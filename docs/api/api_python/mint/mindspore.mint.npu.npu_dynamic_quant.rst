mindspore.mint.npu.npu_dynamic_quant
====================================

.. py:function:: mindspore.mint.npu.npu_dynamic_quant(input, *, smooth_scales=None, group_index=None, dst_type=None, quant_mode="pertoken", dst_type_max=0.0)

    对输入进行对称动态量化，返回量化数据和缩放系数。

    .. versionadded:: 3.0

    .. note::
        该接口仅用于Ascend PyNative模式下的推理。A2支持按token量化到int8或打包的int4。
        Ascend 950还支持按通道和按张量量化，以及8位浮点输出。具体参数组合受芯片和CANN版本限制。

        分组量化需要 ``aclnnDynamicQuantV2`` 。基础接口会忽略 `group_index` 并按token计算缩放因子。
        当V2可用但V3和V4均不可用时，V2不会接收 `quant_mode` 和 `dst_type_max` 。
        在上述旧版接口上请使用默认值 ``"pertoken"`` 和 ``0.0`` ，以免其他模式申请的缩放因子形状与V2不匹配。
        非零的 `dst_type_max` 需要V4。

    参数：
        - **input** (Tensor) - 至少二维的float16或bfloat16张量。

    关键字参数：
        - **smooth_scales** (Tensor，可选) - 与 `input` 同类型的平滑系数。按token量化时每列对应一个系数，分组时每组提供一行系数。按通道量化时每行对应一个系数。默认值为 ``None`` 。
        - **group_index** (Tensor，可选) - 分组按token量化时各组的累计行数，一维int32张量。每组使用 `smooth_scales` 的一行。默认值为 ``None`` 。
        - **dst_type** (Union[mindspore.dtype, int, Tensor]，可选) - 目标类型或上游对应编号。可取int8（1或258）、qint4x2（16）、float8_e5m2（23或291）、float8_e4m3fn（24或292）或hifloat8（290）。编号也可以用单元素Tensor表示。默认值为 ``None`` ，表示int8。
        - **quant_mode** (str，可选) - 量化粒度。可取 ``"pertoken"`` 、 ``"perchannel"`` 或 ``"pertensor"`` 。默认值为 ``"pertoken"`` 。
        - **dst_type_max** (Union[float, Tensor]，可选) - Ascend 950上hifloat8的最大幅值，范围为[0, 32768]。Tensor必须仅有一个元素。默认值为 ``0.0`` ，表示使用该类型的最大值。

    返回：
        由两个Tensor组成的元组。

        - **y** (Tensor) - 量化数据，形状与输入相同，类型为目标类型。qint4x2要求输入末维能被8整除，输出末维缩小为原来的八分之一，每8个值打包成一个int32。hifloat8以uint8存储。
        - **scale** (Tensor) - float32缩放系数。按token和按通道量化时，形状分别为输入去掉最后一维和倒数第二维后的形状。按张量量化时形状为 :math:`(1,)` 。

    异常：
        - **RuntimeError** - 输入少于二维，或qint4x2量化时末维不能被8整除。
