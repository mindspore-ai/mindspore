cann_ops_transformer.mhc_pre_sinkhorn
======================================

.. py:function:: cann_ops_transformer.mhc_pre_sinkhorn(x, phi, alpha, bias, hc_mult, num_iters, hc_eps=1e-6, norm_eps=1e-6)

    先按 RMS 归一化 ``x``，再用 ``phi`` 投影得到 pre/post/residual 三组系数，
    并在 residual 矩阵上执行 ``num_iters`` 次 Sinkhorn 迭代。返回 Attention/MLP
    的输入 ``hin``、Sinkhorn 前的 post 矩阵 ``hPost`` 以及双随机 residual 矩阵 ``hRes``。

    .. note::
        支持 Ascend PyNative 模式的一阶自动求导。启用梯度记录且任一输入张量需要
        梯度时，前向会保存反向所需的五个中间张量，对外仍只返回三个结果。
        关闭梯度记录或冻结全部输入时，不保留这些中间张量。
        训练环境需要同时提供 ``aclnnMhcPreSinkhorn`` 和
        ``aclnnMhcPreSinkhornBackward``。自定义 OPP 须在启动 Python 前配置
        ``ASCEND_CUSTOM_OPP_PATH``。实际支持的输入形状取决于设备和算子包。

    参数：
        - **x** (Tensor) - float16 或 bfloat16 输入，A2 上为 ``(B, S, N, C)``，
          ``N`` 必须等于 `hc_mult`，尾轴 ``C`` 需为 128 的倍数且范围 ``[1, 100000]``
          （ACLNN 参数检查会拒绝非对齐或越界的 ``C``）。3 维 ``(T, N, C)`` 形状在适配层
          已接线，但仅在 Ascend950/960DT 可执行，A2 上由原生产物拒绝。
        - **phi** (Tensor) - float32 投影权重，形状 ``(N*N+2*N, N*C)``。
        - **alpha** (Tensor) - float32 缩放系数，形状 ``(3,)``。
        - **bias** (Tensor) - float32 偏置，形状 ``(N*N+2*N,)``。
        - **hc_mult** (int) - 残差流数量，当前仅支持 ``4``。
        - **num_iters** (int) - Sinkhorn 迭代次数，当前仅支持 ``20``。

    关键字参数：
        - **hc_eps** (float，可选) - Sinkhorn 防除零参数。默认值： ``1e-6``。
        - **norm_eps** (float，可选) - RMS 归一化防除零参数。默认值： ``1e-6``。

    返回：
        tuple[Tensor, Tensor, Tensor] - ``(hin, hPost, hRes)``：``hin`` 与 `x` 同 dtype，
        形状 ``(B, S, C)``；``hPost``/``hRes`` 为 float32，形状分别为 ``(B, S, N)``、
        ``(B, S, N*N)``。

    异常：
        - **TypeError** - 参数无法转换为所需原生类型。
        - **RuntimeError** - 输入 Tensor 未定义，或原生算子不可用、原生调用失败。

    支持平台：
        ``Ascend``
