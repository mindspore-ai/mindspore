mindspore.mint.npu.npu_swiglu
=============================

.. py:function:: mindspore.mint.npu.npu_swiglu(input, dim=-1)

    沿 `dim` 将 `input` 等分为 :math:`A` 和 :math:`B`，计算SwiGLU激活：

    .. math::

        output = A \operatorname{sigmoid}(A) B

    .. versionadded:: 3.0

    .. note::
        支持Ascend A2和Ascend 950训练产品的PyNative模式。
        支持 `input` 的一阶求导，不支持高阶求导。不支持空Tensor和非连续输入。

    参数：
        - **input** (Tensor) - 输入Tensor，数据类型为float16、bfloat16或float32，维数为1到8。`dim` 对应维度的长度必须能被2整除。
        - **dim** (int，可选) - 分割维度，取值范围为 :math:`[-input.ndim, input.ndim - 1]`。默认值： ``-1`` 。

    返回：
        Tensor，数据类型和维数与 `input` 相同，`dim` 对应维度的长度减半。

    异常：
        - **TypeError** - `input` 不是Tensor、数据类型不受支持，或者 `dim` 不是int。
        - **ValueError** - 输入维数或 `dim` 超出范围，或者分割维度的长度为奇数。
