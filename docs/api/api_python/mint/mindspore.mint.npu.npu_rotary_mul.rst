mindspore.mint.npu.npu_rotary_mul
=================================

.. py:function:: mindspore.mint.npu.npu_rotary_mul(input, r1, r2, rotary_mode='half', rotate=None)

    对输入张量应用旋转位置编码（RoPE），计算公式为 ``output = input * r1 + rotate(input) * r2``。

    .. note::
        当前在 PyNative 模式下支持 Ascend A2 和 Ascend 950 训练产品。Ascend 950 额外支持
        ``quarter`` 和 ``interleave-half`` 两种旋转模式。``rotate`` 参数仅在 Ascend A2/A3 上支持，
        且传入 ``rotate`` 时不能进行反向传播。不支持高阶微分。

    参数：
        - **input** (Tensor) - 输入张量，数据类型支持 float16、bfloat16、float32，维度为 3 维或 4 维。
        - **r1** (Tensor) - 余弦旋转系数，数据类型与 `input` 同属 float16、bfloat16、float32，
          维度为 3 维或 4 维，且形状可广播到 `input`。
        - **r2** (Tensor) - 正弦旋转系数，数据类型与 `input` 同属 float16、bfloat16、float32，
          维度为 3 维或 4 维，且形状可广播到 `input`。
        - **rotary_mode** (str, 可选) - 旋转模式，支持 ``"half"``、``"interleave"``；在 Ascend 950 上
          还支持 ``"quarter"`` 和 ``"interleave-half"``。默认值：``"half"``。
        - **rotate** (Tensor, 可选) - 用于对 `input` 做位置变换的二维等价变换矩阵，仅在 Ascend A2/A3 上支持。
          默认值：``None``。

    返回：
        Tensor，形状和数据类型与 `input` 相同。

    异常：
        - **TypeError** - `input`、`r1` 或 `r2` 不是 Tensor，或数据类型不受支持。
        - **TypeError** - `rotary_mode` 不是字符串，或 `rotate` 不是 Tensor 且不为 ``None``。
        - **ValueError** - `input`、`r1` 或 `r2` 的维度不是 3 维或 4 维。
        - **ValueError** - `rotary_mode` 的取值在当前产品上不受支持。
        - **ValueError** - 在 Ascend 950 上传入 `rotate`，或 `rotate` 的维度不是 2 维。

    支持平台：
        ``Ascend``

    样例：
        >>> import mindspore as ms
        >>> import numpy as np
        >>> from mindspore import Tensor, mint
        >>> ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
        >>> x = Tensor(np.random.rand(2, 2, 5, 128).astype(np.float32))
        >>> r1 = Tensor(np.random.rand(1, 2, 1, 128).astype(np.float32))
        >>> r2 = Tensor(np.random.rand(1, 2, 1, 128).astype(np.float32))
        >>> y = mint.npu.npu_rotary_mul(x, r1, r2)
        >>> print(y.shape)
        (2, 2, 5, 128)
