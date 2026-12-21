mindspore.mint._foreach_copy_
============================

.. py:function:: mindspore.mint._foreach_copy_(self, src, non_blocking=False)

    将 ``src`` 序列中的每个张量原地复制到 ``self`` 的对应张量。保留目标形状、数据类型和存储。

    .. note::
        该接口支持Ascend平台的PyNative模式，返回包含原始已修改张量的原始 ``self`` 容器。
        与固定上游foreach接口一致，暂不实现反向导数。
        主机与设备的批量传输按源字节数和目标容量复制，此类传输应使用相同形状和数据类型。
        异步设备到主机复制后，读取主机结果前应先同步设备。
        主机与设备之间的慢速跨类型复制涉及float8_e4m3fn、float8_e5m2、hifloat8或int4时，
        不实现CPU类型回退，在复制前拒绝。此限制不涉及相同类型的复制、
        设备间复制或按原始字节传输的批量路径。
        主机传输应使用连续CPU缓冲区。非连续CPU目标及非连续float8 CPU输入受公共入参转换限制；
        非连续NPU缓冲区可与连续CPU缓冲区配合使用。

    参数：
        - **self** (Union[list[Tensor], tuple[Tensor]]) - 非空目标张量序列。Ascend支持的数据类型包括float16、float32、bfloat16、int32、int64、float64和bool。主机缓冲区使用显式位于CPU的张量。
        - **src** (Union[list[Tensor], tuple[Tensor]]) - 与 ``self`` 等长的源序列。设备到设备的复制支持类型转换及广播到目标形状。
        - **non_blocking** (bool，可选) - 主机与设备之间的复制是否可以异步提交，不改变设备到设备的异步执行方式。默认值： ``False`` 。

    返回：
        Union[list[Tensor], tuple[Tensor]]，原始 ``self`` 容器。

    异常：
        - **TypeError** - 参数类型不符合公开签名。
        - **RuntimeError** - 序列为空、长度不同，或形状、类型及设备组合不支持复制。
        - **RuntimeError** - 请求该算子的反向导数。

    支持平台：
        ``Ascend``

    样例：

    .. code-block:: python

        import mindspore as ms
        from mindspore import Tensor, mint
        ms.set_context(mode=ms.PYNATIVE_MODE)
        values = [Tensor([0., 0.], ms.float32).move_to('Ascend')]
        source = [Tensor([1., 2.], ms.float32).move_to('Ascend')]
        output = mint._foreach_copy_(values, source)
        print(output is values)
        # True
        print(values[0].asnumpy())
        # [1. 2.]
