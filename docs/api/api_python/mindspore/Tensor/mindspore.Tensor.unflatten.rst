mindspore.Tensor.unflatten
==========================

.. py:method:: mindspore.Tensor.unflatten(dim, sizes) -> Tensor

    将Tensor的一个维度展开为多个维度，返回与原Tensor共享数据的视图。
    保留 `dim` 前后的维度，输出数据类型与输入一致。修改共享数据会同时影响两个Tensor。

    .. note::
        当前支持PyNative模式，不支持命名维度。

    参数：
        - **dim** (int) - 要展开的维度，范围为 ``[-self.ndim, self.ndim)`` 。
        - **sizes** (Union[tuple[int], list[int]]) - 非空的新维度大小序列，其乘积必须等于 `dim` 维度的大小。
          允许一个值为 ``-1`` ，根据其他值推断该维度大小。
          当待展开维度大小为零时，同时包含零和 ``-1`` 会导致推断结果不确定。

    返回：
        Tensor，将 `dim` 维度替换为 `sizes` 的视图。

    异常：
        - **TypeError** - `dim` 不是int，或 `sizes` 不是由整数组成的tuple或list。
        - **IndexError** - `dim` 超出有效范围。
        - **ValueError** - 输入为标量，`sizes` 为空、包含小于 ``-1`` 的值、包含多个 ``-1`` 、乘积不匹配或推断大小不确定。

    支持平台：
        ``Ascend``

    样例：
        >>> import mindspore as ms
        >>> import numpy as np
        >>> x = ms.Tensor(np.arange(24).reshape(2, 12), ms.float32)
        >>> y = x.unflatten(1, (3, -1))
        >>> print(y.shape)
        (2, 3, 4)
