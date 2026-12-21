mindspore.mint.npu.npu_grouped_matmul
=====================================

.. py:function:: mindspore.mint.npu.npu_grouped_matmul(x, weight, *, bias=None, scale=None, offset=None, antiquant_scale=None, antiquant_offset=None, per_token_scale=None, group_list=None, activation_input=None, activation_quant_scale=None, activation_quant_offset=None, split_item=0, group_type=None, group_list_type=0, act_type=0, tuning_config=None, output_dtype=None, x_dtype=None, weight_dtype=None, scale_dtype=None, per_token_scale_dtype=None) -> list[Tensor]

    执行分组矩阵乘法。浮点场景下，每组计算 :math:`y_i = x_i @ weight_i + bias_i` 。各组的行数可以不同，
    Tensor 类型的分组信息还支持沿矩阵乘法的归约维度进行分组。量化与反量化参数传递给 Ascend 实现。

    .. note::
        仅支持 Ascend PyNative 模式，不提供自动求导。

        `group_list` 为 Tensor 时选择 Tensor 重载，必须显式传入非 ``None`` 的 `group_type` 。
        `group_list` 为整数列表或元组时选择列表重载。列表重载不接受 `tuning_config` 、 `x_dtype` 、
        `weight_dtype` 、 `scale_dtype` 和 `per_token_scale_dtype` ，其 `per_token_scale` 、激活相关参数、
        `group_type` 、 `group_list_type` 和 `act_type` 不影响计算，与上游列表重载一致。

        逻辑 dtype 覆盖仅重新解释 Tensor 存储，不执行数值类型转换。不支持 Float4 逻辑 dtype 覆盖。
        现有描述符转换不支持原生 qint4x2 输入和 qint4x2 逻辑 dtype 覆盖；原生 qint4x2 权重仅支持
        Tensor 分组信息及连续存储。

        省略 `group_list` 或传入 ``None`` 时优先匹配 Tensor 重载。输入和权重均为多张量时，
        ``group_type=0`` 且 ``split_item=2`` 或 ``3`` 返回拼接后的独立乘法结果；``group_type=-1``
        仅支持 ``split_item=0`` 或 ``1`` ，``group_type=2`` 必须提供 `group_list` 。也可通过
        ``group_list=[]`` 使用独立矩阵乘法的列表重载。
        `split_item` 、 `group_list_type` 或 `act_type` 显式传入 ``None`` 与传入 ``0`` 等效。

        Ascend 950 的 Tensor M 分组使用合并输出，即 `split_item` 为 ``2`` 或 ``3`` 。该设备的普通 INT8 量化
        使用一个输入 Tensor、一个堆叠权重 Tensor 和一个输出 Tensor，其他组合仍须满足当前 CANN 的约束。

    参数：
        - **x** (Union[tuple[Tensor], list[Tensor]]) - 非空输入矩阵序列。浮点计算使用 float16、bfloat16 或 float32。
          量化计算还使用 int8，依赖设备的浮点量化使用 float8_e4m3fn 或 float8_e5m2。
          Ascend 950 的非量化计算应使用 shape 为 :math:`(M, K)` 的二维矩阵。
          高维独立输入取决于设备和 CANN 支持；其输出 shape 保留前导维度，但尚未确立 Ascend 950 的高维数值支持。
        - **weight** (Union[tuple[Tensor], list[Tensor]]) - 非空权重矩阵序列，每个矩阵的 shape 为 :math:`(K_i, N_i)` 。
          Tensor 重载还接受仅包含一个 shape 为 :math:`(G, K, N)` 的堆叠权重 Tensor 的序列。
          dtype 组合、量化存储格式及布局须由当前 CANN 版本和设备支持。

    关键字参数：
        - **bias** (Union[tuple[Tensor], list[Tensor]], 可选) - 每组的偏置。浮点偏置的 shape 为 :math:`(N_i,)` ，
          堆叠权重可以使用堆叠偏置。默认值： ``None`` 。
        - **scale** (Union[tuple[Tensor], list[Tensor]], 可选) - 量化缩放因子，支持的组合取决于输入、权重和输出的 dtype。
          默认值： ``None`` 。
        - **offset** (Union[tuple[Tensor], list[Tensor]], 可选) - 量化偏移量。默认值： ``None`` 。
        - **antiquant_scale** (Union[tuple[Tensor], list[Tensor]], 可选) - 权重反量化缩放因子。默认值： ``None`` 。
        - **antiquant_offset** (Union[tuple[Tensor], list[Tensor]], 可选) - 权重反量化偏移量。默认值： ``None`` 。
        - **per_token_scale** (Union[tuple[Tensor], list[Tensor]], 可选) - Tensor 重载的输入逐 token 量化缩放因子。
          默认值： ``None`` 。
        - **group_list** (Union[Tensor, tuple[int], list[int]], 可选) - 分组信息。Tensor 的 dtype 必须为 int64。
          当 `group_list_type` 为 ``0`` 时，元素为各组的累计结束位置；为 ``1`` 时，元素为各组的大小；
          为 ``2`` 时，shape 为 :math:`(G, 2)` ，每行包含组索引和组大小。整数序列表示各组的累计结束位置。
          多输出时按照累计结束位置分配输出。默认值： ``None`` 。
        - **activation_input** (Union[tuple[Tensor], list[Tensor]], 可选) - 预留的激活输入。默认值： ``None`` 。
        - **activation_quant_scale** (Union[tuple[Tensor], list[Tensor]], 可选) - 预留的激活量化缩放因子。默认值： ``None`` 。
        - **activation_quant_offset** (Union[tuple[Tensor], list[Tensor]], 可选) - 预留的激活量化偏移量。默认值： ``None`` 。
        - **split_item** (int, 可选) - 切分模式。为 ``0`` 或 ``1`` 时每组返回一个 Tensor，为 ``2`` 或 ``3`` 时返回合并的单个 Tensor。
          默认值： ``0`` 。
        - **group_type** (int, 可选) - Tensor 分组信息的分组维度。 ``-1`` 表示不分组， ``0`` 表示沿行维分组，
          ``2`` 表示沿归约维分组。Tensor 重载要求该参数非 ``None`` 。默认值： ``None`` 。
        - **group_list_type** (int, 可选) - Tensor 分组信息的格式，取值为 ``0`` 、 ``1`` 或 ``2`` 。默认值： ``0`` 。
        - **act_type** (int, 可选) - Tensor 重载的激活类型标识。默认值： ``0`` 。
        - **tuning_config** (Union[tuple[int], list[int]], 可选) - Tensor 重载的调优参数，仅由接受该参数的 CANN 执行路径使用。
          默认值： ``None`` 。
        - **output_dtype** (:class:`mindspore.dtype`, 可选) - 输出 dtype。为 ``None`` 时，使用 ``x[0]`` 的 dtype。
          默认值： ``None`` 。
        - **x_dtype** (:class:`mindspore.dtype`, 可选) - Tensor 重载的输入逻辑 dtype。默认值： ``None`` 。
        - **weight_dtype** (:class:`mindspore.dtype`, 可选) - Tensor 重载的权重逻辑 dtype。默认值： ``None`` 。
        - **scale_dtype** (:class:`mindspore.dtype`, 可选) - Tensor 重载的量化缩放因子逻辑 dtype。默认值： ``None`` 。
        - **per_token_scale_dtype** (:class:`mindspore.dtype`, 可选) - Tensor 重载的逐 token 缩放因子逻辑 dtype。
          默认值： ``None`` 。

    返回：
        list[Tensor]，分组矩阵乘法的结果。当 `split_item` 为 ``0`` 或 ``1`` 时，各输出的 shape 为 :math:`(M_i, N_i)` ，
        后端支持高维独立输入时，分配的输出 shape 会保留前导维度，但这不代表已支持高维数值计算。
        当 `split_item` 为 ``2`` 或 ``3`` 时，列表仅包含一个 shape 为
        :math:`(\sum_i M_i, N)` 的 Tensor。沿归约维分组且合并输出时，输出 shape 为 :math:`(G, M, N)` 。
        所有输出使用指定的 `output_dtype` ，未指定时使用 ``x[0]`` 的 dtype。

    异常：
        - **TypeError** - 参数类型不匹配、Tensor 分组信息的 dtype 不是 int64，
          或使用了尚不支持的 qint4x2 输入、列表重载权重或逻辑 dtype 覆盖。
        - **ValueError** - `x` 或 `weight` 为空、切分模式无效，或 Tensor 重载未提供所需的 `group_type` 。

    .. versionadded:: 3.0
