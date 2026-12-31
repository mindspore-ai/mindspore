torch.ops.custom.npu_manifold_constrained_hyper_connection_pre_grad
===================================================================

.. py:function:: torch.ops.custom.npu_manifold_constrained_hyper_connection_pre_grad(x, phi, alpha, h_in_grad, h_post_grad, h_comb_before_grad, inv_rms, mm_res, h_pre, h_post, *, gamma=None, hc_eps=1e-6, grad_x_post=None)

    根据前向使用 ``out_flag=1`` 保存的中间结果，计算流形约束超连接（mHC）输入阶段的梯度。
    前缀形状 :math:`P` 为 :math:`(T,)` 或 :math:`(B,S)`，残差流数量为 :math:`N`，
    投影矩阵行数为 :math:`K=N^2+2N`。

    .. versionadded:: 3.0.0beta

    .. note::
        启动 Python 前需安装适配 Ascend A2 或 A3 的 Omni 训练算子包并配置 OPP 环境。
        Omni 1.5 支持的残差流数量 :math:`N` 为 4、6、8，token 数（:math:`T` 或 :math:`B S`）范围为 1 至 65536。
        宽度 :math:`D` 的范围为 512 至 16384，须为 64 的倍数，且须满足 :math:`ND < 65536`。

    参数：
        - **x** (Tensor) - 形状为 :math:`(P,N,D)` 的前向输入，数据类型为 float16 或 bfloat16。
        - **phi** (Tensor) - 形状为 :math:`(K,ND)` 的 float32 投影矩阵。
        - **alpha** (Tensor) - 形状为 :math:`(3,)` 的 float32 缩放系数。
        - **h_in_grad** (Tensor) - 层输入的梯度，形状为 :math:`(P,D)`，数据类型与 `x` 一致。
        - **h_post_grad** (Tensor) - 输出门控的梯度，形状为 :math:`(P,N)`，数据类型为 float32。
        - **h_comb_before_grad** (Tensor) - Sinkhorn 归一化前残差分数的梯度，形状为 :math:`(P,N,N)`，数据类型为 float32。
        - **inv_rms** (Tensor) - 前向保存的均方根倒数，形状为 :math:`P`，数据类型为 float32。
        - **mm_res** (Tensor) - 前向保存的投影值，形状为 :math:`(P,K)`，数据类型为 float32。
        - **h_pre** (Tensor) - 前向保存的输入门控，形状为 :math:`(P,N)`，数据类型为 float32。
        - **h_post** (Tensor) - 前向保存的输出门控，形状为 :math:`(P,N)`，数据类型为 float32。

    关键字参数：
        - **gamma** (Tensor，可选) - 形状为 :math:`(N,D)` 的 float32 归一化权重。默认值：``None``。
        - **hc_eps** (float，可选) - 前向输入门控的偏移量。默认值：``1e-6``。
        - **grad_x_post** (Tensor，可选) - 形状和数据类型与 `x` 一致的残差梯度。仅 V2 设备接口累加该值。默认值：``None``。

    返回：
        按以下顺序返回 5 个 Tensor 构成的元组。

        1. 形状和数据类型与 `x` 一致的输入梯度。
        2. 与 `phi` 同形状的 float32 投影矩阵梯度。
        3. 与 `alpha` 同形状的 float32 缩放系数梯度。
        4. 形状为 :math:`(K,)` 的 float32 偏置梯度。
        5. 形状为 :math:`(N,D)` 的 float32 归一化权重梯度，仅在传入 `gamma` 时使用。

    异常：
        - **TypeError** - Tensor 参数缺少设备信息，或将仅限关键字的参数按位置传入。
        - **RuntimeError** - 必填 Tensor 为空，或已安装的 Omni 算子拒绝输入。

    支持平台：
        ``Ascend``

    样例：

    .. code-block:: python

        >>> import msadapter as torch
        >>> import omni_training_custom_ops
        >>> def zeros(*shape, dtype=torch.float32):
        ...     return torch.zeros(shape, device="npu", dtype=dtype)
        >>> x = zeros(1024, 4, 2560, dtype=torch.bfloat16)
        >>> grads = torch.ops.custom.npu_manifold_constrained_hyper_connection_pre_grad(
        ...     x, zeros(24, 10240), zeros(3), zeros(1024, 2560, dtype=x.dtype), zeros(1024, 4),
        ...     zeros(1024, 4, 4), zeros(1024) + 1000, zeros(1024, 24), zeros(1024, 4) + 0.500001,
        ...     zeros(1024, 4) + 1, gamma=zeros(4, 2560))
        >>> print(tuple(grads[0].shape))
        (1024, 4, 2560)
