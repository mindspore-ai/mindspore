mindspore.mint.npu.npu_swiglu_mx_quant_with_dual_axis
=====================================================

.. py:function:: mindspore.mint.npu.npu_swiglu_mx_quant_with_dual_axis(x, *, group_index=None, activate_left=True, round_mode="rint", scale_alg=1, dst_type=24, dst_type_max=0.0)

    对输入执行SwiGLU，再分别沿最后两个轴进行MX量化。将shape为 :math:`(M, 2N)` 的 `x` 沿最后一维等分，对选定的一半执行SiLU并与另一半相乘，得到shape为 :math:`(M,N)` 的待量化数据。
    每32个值对应一个缩放因子，每两个相邻缩放因子组成一对。未分组时 :math:`G=\lceil M/64 \rceil` ，分组时 :math:`G=\lfloor M/64 \rfloor + \text{len}(group\_index)` 。

    .. note::
        支持Ascend 950的PyNative模式，不支持自动求导。

    参数：
        - **x** (Tensor) - 二维float16或bfloat16输入，最后一维为偶数。FP4量化时最后一维必须是4的倍数。
        - **group_index** (Tensor，可选) - 一维int64张量，表示沿倒数第二维进行量化时各组的累积行数。默认值： ``None`` 。
        - **activate_left** (bool，可选) - 取 ``True`` 时对左半部分执行SiLU，否则对右半部分执行。默认值： ``True`` 。
        - **round_mode** (str，可选) - 舍入模式，仅支持 ``"rint"`` 。默认值： ``"rint"`` 。
        - **scale_alg** (int，可选) - 缩放因子算法，支持 ``0`` 和 ``1`` 。FP4量化要求取 ``0`` 。默认值： ``1`` 。
        - **dst_type** (Union[int, mindspore.dtype]，可选) - 目标格式。FP8支持 ``mindspore.float8_e4m3fn`` 和 ``mindspore.float8_e5m2`` 。传入整数时， ``24`` 或 ``292`` 表示float8_e4m3fn， ``23`` 或 ``291`` 表示float8_e5m2， ``296`` 表示float4_e2m1， ``297`` 表示float4_e1m2。默认值： ``24`` 。
        - **dst_type_max** (float，可选) - 目标格式的最大值。默认值： ``0.0`` 。

    返回：
        依次包含以下四个Tensor的元组。

        - **y1** (Tensor) - 沿最后一维量化的结果。FP8使用指定的数据类型，shape为 :math:`(M,N)` 。FP4将两个值打包为一个uint8，shape为 :math:`(M,N/2)` 。
        - **mxscale1** (Tensor) - 以uint8存储的E8M0缩放因子，shape为 :math:`(M, \lceil N/64 \rceil, 2)` 。
        - **y2** (Tensor) - 沿倒数第二维量化的结果，数据类型和shape与 `y1` 相同。
        - **mxscale2** (Tensor) - 以uint8存储的E8M0缩放因子，shape为 :math:`(G, N, 2)` 。

    异常：
        - **RuntimeError** - 输入shape或量化参数不受支持。
        - **IndexError** - `group_index` 是零维Tensor。
