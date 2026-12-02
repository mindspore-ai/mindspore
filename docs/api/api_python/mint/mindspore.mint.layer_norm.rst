mindspore.mint.layer_norm
========================

.. py:function:: mindspore.mint.layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5, cudnn_enable=True)

    在输入的最后若干维度执行层归一化，使用有偏方差估计。可选的仿射参数分别对归一化结果进行缩放和偏移。

    .. note::
        本接口支持Ascend上的PyNative模式。`cudnn_enable` 在PyTorch中控制CUDA后端，在Ascend上不影响计算。

    参数：
        - **input** (Tensor) - 输入Tensor，数据类型为float16、float32或bfloat16。
        - **normalized_shape** (Union[tuple[int], list[int]]) - 非空的归一化shape，须与输入最后若干维度一致。
        - **weight** (Union[Tensor, None]，可选) - 缩放Tensor，shape为 `normalized_shape`。为 ``None`` 时不缩放。默认值： ``None``。
        - **bias** (Union[Tensor, None]，可选) - 偏置Tensor，shape为 `normalized_shape`。为 ``None`` 时不偏移。默认值： ``None``。
        - **eps** (float，可选) - 为保证数值稳定性而加到方差上的值。默认值： ``1e-5``。
        - **cudnn_enable** (bool，可选) - 是否启用cuDNN，在Ascend上无效果。默认值： ``True``。

    返回：
        Tensor，shape和数据类型与 `input` 相同。

    异常：
        - **TypeError** - `normalized_shape` 不是整数的tuple或list，或 `cudnn_enable` 不是bool。
        - **ValueError** - `normalized_shape` 为空或与输入shape不匹配。
        - **ValueError** - `weight` 或 `bias` 的shape与 `normalized_shape` 不同。

    支持平台：
        ``Ascend``
