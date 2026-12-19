mindspore.mint.npu.npu_rms_norm
===============================

.. py:function:: mindspore.mint.npu.npu_rms_norm(input, gamma, epsilon=1e-6)

    对 `input` 的最后 ``gamma.ndim`` 个维度执行均方根归一化，并乘以缩放参数 `gamma` 。

    .. math::
        y = \frac{input}{\sqrt{\operatorname{mean}(input^2) + \epsilon}} \gamma

    .. note::
        仅支持 Ascend PyNative 模式。支持 `input` 和 `gamma` 的一阶反向，不支持高阶反向。
        辅助输出 `rstd` 不参与求导。不支持 float64 输入。
        仅当 `epsilon` 原始双精度值的绝对值大于 double 机器精度（约 ``2.22e-16`` ），
        且其与 float32 值的绝对差小于 ``1e-6`` 时，使用原始双精度值；否则使用 float32 值。

    参数：
        - **input** (Tensor) - 输入张量，数据类型为 float16、bfloat16 或 float32。
        - **gamma** (Tensor) - 缩放张量，shape 必须与 `input` 的最后若干维相同。
          数据类型须与 `input` 相同，或为 float32。
        - **epsilon** (float，可选) - 加在均方值上的非负数，用于数值稳定。默认值： ``1e-6`` 。

    返回：
        tuple[Tensor, Tensor]，包含以下两个张量：

        - **y** (Tensor) - 归一化结果，shape 和数据类型与 `input` 相同。
        - **rstd** (Tensor) - 均方根的倒数，数据类型为 float32。
          shape 为 `input` 的 shape，并将最后 ``gamma.ndim`` 个维度替换为 1。

    异常：
        - **TypeError** - `input` 或 `gamma` 不是 Tensor，或数据类型不支持。
        - **TypeError** - `gamma` 的数据类型既不与 `input` 相同，也不是 float32。
        - **ValueError** - `gamma` 的 shape 与 `input` 的最后若干维不匹配。

    支持平台：
        ``Ascend``
