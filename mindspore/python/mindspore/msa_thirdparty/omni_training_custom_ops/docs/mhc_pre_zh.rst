torch.ops.custom.npu_manifold_constrained_hyper_connection_pre
==============================================================

.. py:function:: torch.ops.custom.npu_manifold_constrained_hyper_connection_pre(x, phi, alpha, bias, *, gamma=None, out_flag=0, norm_eps=1e-6, hc_eps=1e-6)

    将残差流组合为层输入，计算流形约束超连接（mHC）的门控和残差分数。
    前缀形状 :math:`P` 为 :math:`(T,)` 或 :math:`(B,S)`，残差流数量为 :math:`N`，
    投影矩阵行数为 :math:`K=N^2+2N`。投影值按输入的均方根归一化，
    前 :math:`N` 个通道经缩放、偏置和 sigmoid 运算得到输入门控。

    .. math::

        h_{in}[p,d] = \sum_{i=1}^N h_{pre}[p,i] x[p,i,d]

    .. versionadded:: 3.0.0beta

    .. note::
        启动 Python 前需安装适配 Ascend A2 或 A3 的 Omni 训练算子包并配置 OPP 环境。
        Omni 1.5 支持的残差流数量 :math:`N` 为 4、6、8，且须满足 :math:`ND < 65536`。
        前向的 token 数（:math:`T` 或 :math:`B S`）范围为 1 至 512k，
        宽度 :math:`D` 的范围为 16 至 16384，且须为 16 的倍数。
        反向传播还需安装对应的反向算子，token 数范围为 1 至 65536，
        :math:`D` 的范围为 512 至 16384，且须为 64 的倍数。

    参数：
        - **x** (Tensor) - 形状为 :math:`(P,N,D)` 的残差流，数据类型为 float16 或 bfloat16。
        - **phi** (Tensor) - 形状为 :math:`(K,ND)` 的 float32 投影矩阵。
        - **alpha** (Tensor) - 三组投影的缩放系数，形状为 :math:`(3,)`，数据类型为 float32。
        - **bias** (Tensor) - 形状为 :math:`(K,)` 的 float32 投影偏置。

    关键字参数：
        - **gamma** (Tensor，可选) - 形状为 :math:`(N,D)` 的 float32 归一化权重。默认值：``None``。
        - **out_flag** (int，可选) - 训练时设为 1 以保存辅助结果。默认值：``0``。
        - **norm_eps** (float，可选) - 均方根计算中的偏移量。默认值：``1e-6``。
        - **hc_eps** (float，可选) - 输入门控在 sigmoid 运算后的偏移量。默认值：``1e-6``。

    返回：
        按以下顺序返回 6 个 Tensor 构成的元组。

        1. 形状为 :math:`(P,D)` 的层输入，数据类型与 `x` 一致。
        2. 形状为 :math:`(P,N)` 的 float32 输出门控。
        3. 形状为 :math:`(P,N,N)` 的 float32 残差分数，尚未经过 Sinkhorn 归一化。
        4. 形状为 :math:`P` 的 float32 均方根倒数。
        5. 形状为 :math:`(P,K)` 的 float32 归一化前的投影值。
        6. 形状为 :math:`(P,N)` 的 float32 输入门控。

        后三项仅在 `out_flag` 为 1 时使用。推理时它们的 Meta 形状为 :math:`(0,)`，
        Ascend 内核仍接收完整形状的输出缓冲区。

    异常：
        - **TypeError** - Tensor 参数缺少设备信息，或将仅限关键字的参数按位置传入。
        - **RuntimeError** - 必填 Tensor 为空，或已安装的 Omni 算子拒绝输入。

    支持平台：
        ``Ascend``

    样例：

    .. code-block:: python

        >>> import msadapter as torch
        >>> import omni_training_custom_ops
        >>> x = torch.zeros((1024, 4, 2560), device="npu", dtype=torch.bfloat16)
        >>> phi = torch.zeros((24, 10240), device="npu", dtype=torch.float32)
        >>> alpha = torch.ones((3,), device="npu", dtype=torch.float32)
        >>> bias = torch.zeros((24,), device="npu", dtype=torch.float32)
        >>> results = torch.ops.custom.npu_manifold_constrained_hyper_connection_pre(x, phi, alpha, bias, out_flag=1)
        >>> print(tuple(results[0].shape))
        (1024, 2560)
