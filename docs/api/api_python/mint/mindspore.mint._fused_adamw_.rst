mindspore.mint._fused_adamw_
==========================

.. py:function:: mindspore.mint._fused_adamw_(self, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, *, lr, beta1, beta2, weight_decay, eps, amsgrad, maximize, grad_scale=None, found_inf=None)

    使用融合 AdamW 原地更新列表中的每个参数及其优化器状态，返回 ``None``。
    每个 ``state_steps`` 表示当前从 1 开始的步数，本接口不会增加步数或修改梯度。
    六个列表中的 Tensor 必须在相同设备上。

    .. note::
        仅支持 PyNative 模式。对齐 torch_npu 2.13.0 的标量学习率 Ascend 路径，接受但忽略
        ``grad_scale`` 和 ``found_inf``，因此 ``found_inf`` 不会阻止更新。
        不支持该版本中使用 CPU 回退的 Tensor 学习率。

    参数：
        - **self** (Union[tuple[Tensor], list[Tensor]]) - 待更新参数列表，支持 float16、float32 和 bfloat16，形状任意。
        - **grads** (Union[tuple[Tensor], list[Tensor]]) - 对应的梯度列表。
        - **exp_avgs** (Union[tuple[Tensor], list[Tensor]]) - 一阶矩状态列表。
        - **exp_avg_sqs** (Union[tuple[Tensor], list[Tensor]]) - 二阶矩状态列表。
        - **max_exp_avg_sqs** (Union[tuple[Tensor], list[Tensor]]) - AMSGrad 最大二阶矩状态列表，``amsgrad=False`` 时可为空。
        - **state_steps** (Union[tuple[Tensor], list[Tensor]]) - 各参数的当前步数列表，支持 float32 或 int64，每个 Tensor 包含一个元素。

    关键字参数：
        - **lr** (float) - 学习率。
        - **beta1** (float) - 一阶矩的指数衰减率。
        - **beta2** (float) - 二阶矩的指数衰减率。
        - **weight_decay** (float) - 解耦权重衰减系数。
        - **eps** (float) - 分母的 epsilon。
        - **amsgrad** (bool) - 是否启用 AMSGrad。
        - **maximize** (bool) - 是否最大化目标函数。
        - **grad_scale** (Tensor, 可选) - 兼容参数。默认值：``None``。
        - **found_inf** (Tensor, 可选) - 兼容参数。默认值：``None``。

    返回：
        None。

    异常：
        - **RuntimeError** - 除允许为空的 ``max_exp_avg_sqs`` 外，各列表长度不一致，或 Tensor 设备不一致。
        - **TypeError** - ``lr`` 是 Tensor。
        - **NotImplementedError** - 六个列表均为空，且两个 AMP 参数均为 ``None``。

    支持平台：
        ``Ascend``
