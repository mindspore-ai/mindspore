mindspore.mint.npu.npu_moe_token_unpermute
==========================================

.. py:function:: mindspore.mint.npu.npu_moe_token_unpermute(permuted_tokens, sorted_indices, probs=None, padded_mode=False, restore_shape=None)

    根据 `sorted_indices` 存储的下标从 `permuted_tokens` 中恢复MoE token顺序；当传入 `probs` 时与对应概率加权相乘并按专家维度累加求和。

    当 `probs` 非 ``None`` 时，令 :math:`topK` 为 ``probs.shape[1]``，:math:`tokens` 为 ``sorted_indices.shape[0] // topK``：

    .. math::

        O_i = \sum_{j=0}^{topK - 1} P_{i, j} \cdot T_{S_{i \cdot topK + j}}

    当 `probs` 为 ``None`` 时，:math:`topK = 1` 且 :math:`O_i = T_{S_i}`，其中 :math:`T` 表示 `permuted_tokens`，:math:`S` 表示 `sorted_indices`，:math:`P` 表示 `probs`。

    .. versionadded:: 3.0

    .. note::
        - 支持Atlas A2和Ascend 950系列产品的PyNative模式。
        - 支持对 `permuted_tokens` 和 `probs` 的一阶求导，不支持高阶求导。
        - 当前仅支持 ``padded_mode=False``。在Atlas A2系列产品上，``topK`` 需小于等于512。

    参数：
        - **permuted_tokens** (Tensor) - 经过permute计算后的输入token，shape为 :math:`(tokens\_num \times topK\_num, hidden\_size)`。支持数据类型：float16、bfloat16、float32。支持非连续Tensor。
        - **sorted_indices** (Tensor) - 一维索引Tensor，shape为 :math:`(tokens\_num \times topK\_num)`，表示每个槽位在 `permuted_tokens` 中的位置。支持数据类型：int32，取值范围为 :math:`[0, tokens\_num \times topK\_num - 1]` 且无重复索引。支持非连续Tensor。
        - **probs** (Tensor，可选) - 与 `permuted_tokens` 相乘的路由概率权重，shape为 :math:`(tokens\_num, topK\_num)`。支持数据类型：float16、bfloat16、float32，可与 `permuted_tokens` 使用不同的浮点精度。当为 ``None`` 时，:math:`topK\_num` 视为1。默认值：``None``。
        - **padded_mode** (bool，可选) - 是否开启填充模式。当前仅支持 ``False``。默认值：``False``。
        - **restore_shape** (Union[tuple[int], list[int]]，可选) - 当 `padded_mode` 为 ``True`` 时的目标输出shape。默认值：``None``。

    返回：
        Tensor，unpermute计算后的输出Tensor，shape为 :math:`(tokens\_num, hidden\_size)`，数据类型与 `permuted_tokens` 相同。

    异常：
        - **TypeError** - `permuted_tokens` 或 `sorted_indices` 不是Tensor，或 `probs` 既不是 ``None`` 也不是Tensor。
        - **TypeError** - `permuted_tokens` 或 `probs` 的数据类型不是float16、bfloat16或float32，或者 `sorted_indices` 的数据类型不是int32。
        - **TypeError** - `padded_mode` 不是bool，或 `restore_shape` 既不是 ``None`` 也不是int组成的tuple/list。
        - **ValueError** - `permuted_tokens` 不是二维，`sorted_indices` 不是一维，或非空 `probs` 不是二维。
        - **ValueError** - `probs` 的第二维小于等于0，或 `padded_mode` 为 ``True``。

    支持平台：
        ``Ascend``

    样例：

    .. code-block:: python

        >>> import mindspore as ms
        >>> import numpy as np
        >>> from mindspore import Tensor, mint
        >>> ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
        >>> permuted_tokens = Tensor(
        ...     np.array([[1, 1], [2, 2], [3, 3], [4, 4], [1, 1], [2, 2], [3, 3], [4, 4]], np.float16)
        ... )
        >>> sorted_indices = Tensor(np.array([0, 4, 5, 1, 2, 6, 7, 3], np.int32))
        >>> probs = Tensor(np.ones((4, 2), np.float16) / 2)
        >>> out = mint.npu.npu_moe_token_unpermute(permuted_tokens, sorted_indices, probs=probs)
        >>> print(out)
        [[1. 1.]
         [2. 2.]
         [3. 3.]
         [4. 4.]]
