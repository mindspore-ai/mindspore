mindspore.mint.normal
=======================

.. py:function:: mindspore.mint.normal(mean, std, *, generator=None) -> Tensor

    根据正态（高斯）随机数分布生成随机数。各重载均要求传入 `mean` 。
    传入 `size` 时， `mean` 和 `std` 必须为标量，也支持转换零维标量Tensor；
    Tensor重载不接收 `size` ，不会忽略该参数。

    参数：
        - **mean** (Union[Tensor]) - 每个元素的均值，shape与 `std` 相同。
        - **std** (Union[Tensor]) - 每个元素的标准差，shape与 `mean` 相同。 `std` 的值大于等于0。

    关键字参数：
        - **generator** (generator，可选) - MindSpore随机种子。默认值： ``None``。

    返回：
        Tensor，输出tensor的shape和 `mean` 的shape相同。

    异常：
        - **TypeError** - 如果 `mean` 或 `std` 不是Union[float, Tensor]。

    .. py:function:: mindspore.mint.normal(mean, std, *, generator=None) -> Tensor
        :noindex:

    与上面接口类似。但所有生成的元素共享同一个均值。

    参数：
        - **mean** (float) - 每个元素的均值。
        - **std** (Tensor) - 每个元素的标准差。 `std` 的值大于等于0。

    返回：
        Tensor，输出tensor的shape和 `std` 的shape相同。

    .. py:function:: mindspore.mint.normal(mean, std=1.0, *, generator=None) -> Tensor
        :noindex:

    与上面接口类似。但所有生成的元素共享同一个标准差。

    参数：
        - **mean** (Tensor) - 每个元素的均值。
        - **std** (float，可选) - 每个元素的标准差。 `std` 的值大于等于0。默认值： ``1.0``。

    返回：
        Tensor，输出tensor的shape和 `mean` 的shape相同。

    .. py:function:: mindspore.mint.normal(mean, std, size, *, generator=None, dtype=None, device=None, pin_memory=False) -> Tensor
        :noindex:

    与上面接口类似。但所有生成的元素共享同一个均值和标准差。输出Tensor的大小由 `size` 指定。

    参数：
        - **mean** (float) - 每个元素的均值。
        - **std** (float) - 每个元素的标准差。
        - **size** (Union[tuple[int], list[int]]) - 输出shape，标量工厂重载中必填。

    关键字参数：
        - **generator** (:class:`mindspore.Generator`, 可选) - 伪随机数生成器。默认值： ``None`` ，使用执行设备的默认Generator。
        - **dtype** (:class:`mindspore.dtype`, 可选) - 工厂重载的输出类型，支持 ``float16`` 、 ``float32`` 和 ``float64`` 。标量工厂的 ``bfloat16`` 支持取决于ACLNN，在Ascend 910B、CANN 9.0环境下不支持。默认值： ``None`` ，使用 ``mindspore.float32`` 。
        - **device** (str, 可选) - 工厂重载的输出设备，支持 ``"Ascend"`` 、 ``"npu"`` 和 ``"meta"`` 。默认值： ``None`` ，使用当前设备。暂不支持CPU执行。
        - **pin_memory** (Union[bool, None], 可选) - 工厂重载的分配选项。与PTA的NPU分配路径一致，Ascend输出使用未锁页的设备存储。默认值： ``False`` 。 ``None`` 与 ``False`` 行为相同。

    返回：
        Tensor，shape为 `size` 。
