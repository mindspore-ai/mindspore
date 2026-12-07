mindspore.mint.optim.SparseAdam
=============================

.. py:class:: mindspore.mint.optim.SparseAdam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, maximize=False)

    对具有真实稀疏COO梯度的稠密参数执行掩码Adam更新。
    先合并重复坐标，再仅更新梯度中已存储坐标对应的参数和一、二阶矩。
    显式存储的零参与更新，未存储的坐标保持不变。动量状态为稠密张量。

    .. note::
        仅支持PyNative模式，不支持对优化过程求导。通过 ``optimizer(gradients)``
        传入按参数顺序排列的COO梯度。``None`` 梯度跳过该参数及其步数；
        空COO梯度递增该参数步数，但不修改参数或动量。
        也可通过 ``step(closure=None)`` 使用保留的参数梯度。
        当前依赖统一稀疏Tensor的CPU前向路径；稀疏自动微分为独立特性，本接口不新增梯度生产能力。

    参数：
        - **params** (Iterable[Parameter]、Iterable[tuple[str, Parameter]]或Iterable[dict]) - 稠密实数参数、命名参数或参数组字典。
          参数类型为float16、float32、float64或bfloat16。
        - **lr** (Union[float, Tensor]，可选) - 正学习率。Tensor必须只有一个元素，并在参数组中保留原对象。默认值：``1e-3``。
        - **betas** (tuple[float, float]，可选) - 一、二阶矩的衰减系数，取值范围为[0, 1)。默认值：``(0.9, 0.999)``。
        - **eps** (float，可选) - 加入分母的正数，提高数值稳定性。默认值：``1e-8``。
        - **maximize** (bool，可选) - 是否最大化目标函数。默认值：``False``。

    输入：
        - **gradients** (tuple[Tensor或None]) - 与参数shape和dtype一致的真实COO梯度。
          坐标shape为 ``(sparse_dim, nnz)``，值的shape为 ``(nnz, *dense_shape)``。

    输出：
        bool，完成更新后返回 ``True``。

    异常：
        - **ValueError** - 参数为空、为复数、超参数超出允许范围，或梯度shape/dtype与参数不一致。
        - **TypeError** - `params` 中的元素不是Parameter。
        - **RuntimeError** - 梯度为稠密张量或当前不是PyNative模式。

    支持平台：
        ``CPU``

    .. py:method:: step(closure=None)

        使用保留的参数梯度更新。可选闭包重新计算并返回损失，方法返回该损失；省略时返回 ``None``。

    .. py:method:: zero_grad(set_to_none=True)

        清除保留的梯度。设为 ``False`` 时将稠密梯度值清零，并清空稀疏梯度的存储条目。

    .. py:method:: state_dict()

        返回按参数顺序编号的参数组及逐参数步数、一阶矩、二阶矩。

    .. py:method:: load_state_dict(state_dict)

        按当前参数组顺序恢复优化器状态。参数组数量及各组参数数量须一致。
