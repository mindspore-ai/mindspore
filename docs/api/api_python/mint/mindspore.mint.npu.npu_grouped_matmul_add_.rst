mindspore.mint.npu.npu_grouped_matmul_add_
==========================================

.. py:function:: mindspore.mint.npu.npu_grouped_matmul_add_(self, x, weight, group_list, *, transpose_x=True, transpose_weight=False, group_type=2, group_list_type=0) -> Tensor

    在 Ascend 上计算分组矩阵乘法，并与输入矩阵 `self` 累加。

    对 K 轴分组，第 :math:`i` 组的计算为：

    .. math::

        y_i^{out} = x_i^T @ weight_i + y_i^{in},

    其中 :math:`x_i` 和 :math:`weight_i` 分别为 `x` 和 `weight` 沿第一维切片的第 :math:`i` 组，
    形状分别为 :math:`(k_i, M)` 和 :math:`(k_i, N)` 。`self` 的形状为 :math:`(g, M, N)` ，
    其中 :math:`g` 为分组个数。与 torch_npu 一致，累加结果会原地写回 `self` ，并返回与 `self` 共享存储的累加结果 Tensor。

    .. versionadded:: 3.0

    .. note::
        仅支持 Ascend A2 和 Ascend 950 的 PyNative 模式，不提供自动求导。本接口为原地版本
        `torch_npu.npu_grouped_matmul_add_` 的对应实现，返回的 Tensor 与已原地更新的 `self` 共享存储。

        按各组大小分组需要 Ascend 950 和 CANN 的 ``aclnnGroupedMatmulAddV2`` 接口。
        在 Ascend A2 或使用旧版接口时，请传入各组的累计结束位置。

    参数：
        - **self** (Tensor) - 累加矩阵，shape 为 :math:`(g, M, N)` ，dtype 为 float32。
        - **x** (Tensor) - 输入矩阵，shape 为 :math:`(K, M)` ，dtype 为 float16 或 bfloat16。
        - **weight** (Tensor) - 权重矩阵，shape 为 :math:`(K, N)` ，dtype 须与 `x` 一致。
        - **group_list** (Tensor) - 一维 int64 分组信息，最多包含 1024 个元素。
          当 `group_list_type` 为 ``0`` 时，元素为各组的累计结束位置；为 ``1`` 时，元素为各组的大小。

    关键字参数：
        - **transpose_x** (bool, 可选) - `x` 是否转置。仅支持 ``True`` 。默认值： ``True`` 。
        - **transpose_weight** (bool, 可选) - `weight` 是否转置。仅支持 ``False`` 。默认值： ``False`` 。
        - **group_type** (int, 可选) - 分组类型。仅支持 ``2`` （K 轴分组）。默认值： ``2`` 。
        - **group_list_type** (int, 可选) - `group_list` 的解释方式。可取 ``0`` （累计结束位置）
          或 ``1`` （各组大小）。显式传入 ``None`` 时按 ``0`` 处理。默认值： ``0`` 。

    返回：
        Tensor，shape 和 dtype 与 `self` 相同，且与原地更新后的 `self` 共享存储。

    异常：
        - **TypeError** - `x` 或 `weight` 的 dtype 不是 float16 或 bfloat16，二者 dtype 不一致，
          `self` 的 dtype 不是 float32，或 `group_list` 的 dtype 不是 int64。
        - **ValueError** - 维度、shape、分组个数或关键字参数取值不受支持。
