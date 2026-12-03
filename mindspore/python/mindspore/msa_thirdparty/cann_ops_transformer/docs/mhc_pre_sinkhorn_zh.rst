cann_ops_transformer.mhc_pre_sinkhorn
======================================

.. py:function:: cann_ops_transformer.mhc_pre_sinkhorn(x, phi, alpha, bias, hc_mult, num_iters, hc_eps=1e-6, norm_eps=1e-6)

    先按 RMS 归一化 ``x``，再用 ``phi`` 投影得到 pre/post/residual 三组系数，
    并在 residual 矩阵上执行 ``num_iters`` 次 Sinkhorn 迭代。返回 Attention/MLP
    的输入 ``hin``、Sinkhorn 前的 post 矩阵 ``hPost`` 以及双随机 residual 矩阵 ``hRes``。

    .. note::
        仅支持 Ascend PyNative 裸前向，无 autograd 规则。上游反向接口
        ``mhc_pre_sinkhorn_backward``、图模式不在本次接入范围内。
        需要包含 ``aclnnMhcPreSinkhorn`` 的兼容 CANN ops-transformer 原生包；
        Python 包装 wheel 不提供该内核。自定义 OPP 必须在启动 Python 前配置
        ``ASCEND_CUSTOM_OPP_PATH``。共享 MSAdapter 桥接库随 MindSpore 预编译，
        首次调用时加载，不执行 JIT。
        设备内核：A2/A3（ascend910b）仅支持 4 维 BSND；3 维 TND 为 Ascend950/960DT
        专属。适配层对 3 维输入已接线并可推导 TND 形状，但在 A2 上由原生产物拒绝
        （EZ1001，3 维仅支持 Ascend950/960DT）。本机只安装 ascend910b 内核，
        ascend950/960 均无对应设备内核，A5/950 未实测。

        autograd 差异（已知、有意保留的缺口，见 D1）：上游
        ``cann_ops_transformer.mhc_pre_sinkhorn`` 在任一输入 ``requires_grad=True``
        时切换到 ``autograd.Function`` 并返回可微输出；本适配层始终走仅有前向的
        ACLNN 路径，``requires_grad`` 会被接受但三个返回值 ``requires_grad=False``
        且无 ``grad_fn``，对其调用 ``backward()`` 会报错而不会产生输入梯度。
        在独立的反向算子接入前，不要把它当作可微阶段使用。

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
