mindspore.Tensor.square_
========================

.. py:method:: mindspore.Tensor.square_()

    将当前张量的每个元素原地平方，并返回当前张量。形状、数据类型和存储保持不变，已有视图可以观察到更新后的值。

    .. note::
        该接口支持 Ascend 平台的 PyNative 模式。支持的数据类型为 uint8、int8、int16、int32、int64、
        float16、bfloat16、float32、float64、complex64 和 complex128。
        需要梯度的叶子张量不允许原地修改。

    返回：
        Tensor，元素已平方的当前张量。

    异常：
        - **RuntimeError** - 张量的数据类型为 bool，或张量是需要梯度的叶子张量。
