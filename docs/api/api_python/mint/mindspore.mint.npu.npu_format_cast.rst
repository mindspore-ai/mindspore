mindspore.mint.npu.npu_format_cast
===================================

.. py:function:: mindspore.mint.npu.npu_format_cast(input, acl_format, *, customize_dtype=None, input_dtype=None)

    转换Ascend张量的物理存储格式。也可以调用 ``npu_format_cast(input, dst, *, customize_dtype=None, input_dtype=None)`` ，
    通过参考张量指定目标格式。

    .. note::
        支持Ascend PyNative模式。可用的存储格式和数据类型组合取决于芯片与CANN版本。
        格式相同时，返回值可能与输入共享存储。输入的梯度等于传入的梯度。
        设备支持时，显式转换使用内部格式。在主机读取数值前，先将张量转换回原始稠密格式。
        直接读取NHWC或使用非默认分块宽度的私有格式时，可能出现数值重排或读取失败。

    参数：
        - **input** (Tensor) - 输入张量。转换后保持逻辑形状和数据类型。
        - **acl_format** (int) - 目标ACL格式，例如2表示ND，29表示FRACTAL_NZ。
        - **dst** (Tensor) - 第二个重载中用于替代 `acl_format` 的Ascend张量，仅使用其存储格式。

    关键字参数：
        - **customize_dtype** (Union[mindspore.dtype, int]，可选) - 指定存储分块的数据类型或对应编号。默认值为 ``None`` ，此时若显式传入 `input_dtype` 则按该类型分块，否则按设备默认规则分块。
        - **input_dtype** (Union[mindspore.dtype, int]，可选) - 设备描述符使用的输入逻辑类型或对应编号。默认值为 ``None`` ，使用输入张量的数据类型。

    返回：
        Tensor，逻辑形状和数据类型与 `input` 相同，物理存储可能包含填充。

    异常：
        - **RuntimeError** - 设备不支持指定的格式或数据类型组合。
