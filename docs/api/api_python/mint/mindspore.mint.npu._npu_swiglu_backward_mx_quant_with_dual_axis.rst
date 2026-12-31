mindspore.mint.npu._npu_swiglu_backward_mx_quant_with_dual_axis
===============================================================

.. py:function:: mindspore.mint.npu._npu_swiglu_backward_mx_quant_with_dual_axis(x, y_grad, *, group_index=None, activate_left=True, round_mode="rint", scale_alg=1, dst_type=24, dst_type_max=0.0)

    计算SwiGLU的输入梯度，分别沿最后两个轴对梯度进行MX量化。设 `x` 最后两维为 :math:`(M, N)` ，梯度shape与 `x` 相同。
    每32个值对应一个缩放因子，每两个相邻缩放因子组成一对。未分组时 :math:`G=\lceil M/64 \rceil` ，分组时 :math:`G=\lfloor M/64 \rfloor + \text{len}(group\_index)` 。

    .. note::
        支持Ascend 950的PyNative模式，不支持自动求导。
        若指定 `group_index` ，仅使用 `y1` 、 `mxscale1` 和 `y2` 中各组覆盖的行，以及 `mxscale2` 中对应的缩放因子。
        输出shape表示分配的容量。未分组的尾行和预留的缩放槽的值未定义。
        例如，输入有128行且分组终点为 ``[2, 4]`` 时，只有前4行梯度有效。
        分组终点为 ``[3, 128]`` 时，全部梯度有效，但 `mxscale2` 的最后一个预留槽不参与计算。

    参数：
        - **x** (Tensor) - SwiGLU输入，数据类型为float16或bfloat16，至少为二维，最后一维是64的正整数倍。
        - **y_grad** (Tensor) - SwiGLU输出梯度，数据类型与 `x` 相同，最后一维长度为 `x` 的一半，其他维度与 `x` 一致。
        - **group_index** (Tensor，可选) - 一维int64张量，表示沿倒数第二维进行量化时各组的累积行数。默认值： ``None`` 。
        - **activate_left** (bool，可选) - 是否对左半部分执行SiLU，仅支持 ``True`` 。默认值： ``True`` 。
        - **round_mode** (str，可选) - 舍入模式，仅支持 ``"rint"`` 。默认值： ``"rint"`` 。
        - **scale_alg** (int，可选) - 缩放因子算法，仅支持 ``1`` 。默认值： ``1`` 。
        - **dst_type** (Union[int, mindspore.dtype]，可选) - 目标格式。FP8支持 ``mindspore.float8_e4m3fn`` 。传入整数时， ``24`` 或 ``292`` 表示float8_e4m3fn。默认值： ``24`` 。
        - **dst_type_max** (float，可选) - 目标格式的最大值。默认值： ``0.0`` 。

    返回：
        依次包含以下四个Tensor的元组。

        - **y1** (Tensor) - 沿最后一维量化的梯度，数据类型为float8_e4m3fn，shape与 `x` 相同。
        - **mxscale1** (Tensor) - 以uint8存储的E8M0缩放因子，shape为 :math:`(..., M, \lceil N/64 \rceil, 2)` 。
        - **y2** (Tensor) - 沿倒数第二维量化的梯度，数据类型和shape与 `y1` 相同。
        - **mxscale2** (Tensor) - 以uint8存储的E8M0缩放因子，shape为 :math:`(..., G, N, 2)` 。

    异常：
        - **RuntimeError** - 输入shape或量化参数不受支持。
        - **IndexError** - `group_index` 是零维Tensor。
