cann_ops_transformer.mhc_pre_sinkhorn_backward
==============================================

.. py:function:: cann_ops_transformer.mhc_pre_sinkhorn_backward(grad_hin, grad_h_post, grad_h_res, x, phi, alpha, bias, h_pre, hc_before_norm, inv_rms, sum_out, norm_out, hc_eps=1e-06)

    计算 mHC 前向 :math:`\mathrm{MhcPreSinkhorn}(x, \phi, \alpha, \mathrm{bias})`
    的反向梯度。给定其三个输出（``h_in``、``h_post``、``h_res``）的梯度以及前向
    保存的中间值，返回对 ``x``、``phi``、``alpha``、``bias`` 的四个梯度。

    .. note::
        仅支持 Ascend PyNative 裸反向，无 autograd 规则，不支持高阶反向、图模式
        或 KBK。A2/A3 仅支持秩 4 的 BSND 布局且 ``N`` 必须为 4；秩 3（TND）布局
        及 ``N`` 不为 4 仅在 Ascend 950 上支持。需要包含
        ``aclnnMhcPreSinkhornBackward`` 的兼容 CANN ops-transformer 原生包；
        Python 包装 wheel 不提供该内核。自定义 OPP 必须在启动 Python 前配置
        ``ASCEND_CUSTOM_OPP_PATH``。共享 MSAdapter 桥接库随 MindSpore 预编译，
        首次调用时加载，不执行 JIT。

    参数：
        - **grad_hin** (Tensor) - ``h_in`` 的梯度，形状为 :math:`(B, S, C)`，
          数据类型为 float16 或 bfloat16。
        - **grad_h_post** (Tensor) - ``h_post`` 的梯度，形状为 :math:`(B, S, N)`，
          数据类型为 float32。
        - **grad_h_res** (Tensor) - ``h_res`` 的梯度，形状为 :math:`(B, S, N, N)`
          或 :math:`(B, S, N*N)`，数据类型为 float32。
        - **x** (Tensor) - 前向输入，形状为 :math:`(B, S, N, C)`，数据类型为
          float16 或 bfloat16，且与 ``grad_hin`` 一致。
        - **phi** (Tensor) - 前向投影矩阵，形状为 :math:`(2N+N^2, N*C)`，数据类型为 float32。
        - **alpha** (Tensor) - 前向缩放系数，形状为 :math:`(3,)`，数据类型为 float32。
        - **bias** (Tensor) - 前向偏置，形状为 :math:`(2N+N^2,)`，数据类型为 float32。
        - **h_pre** (Tensor) - 前向门控输出，形状为 :math:`(B, S, N)`，数据类型为 float32。
        - **hc_before_norm** (Tensor) - 前向投影输出，形状为 :math:`(B, S, 2N+N^2)`，
          数据类型为 float32。
        - **inv_rms** (Tensor) - 前向倒数 RMS，形状为 :math:`(B, S, 1)`，数据类型为 float32。
        - **sum_out** (Tensor) - 前向 Sinkhorn 行列和，形状为
          :math:`(2\,sk\_iter\_count, B, S, N)`，其中 ``sk_iter_count`` 为 20，数据类型为 float32。
        - **norm_out** (Tensor) - 前向 Sinkhorn 归一化矩阵，形状为
          :math:`(2\,sk\_iter\_count, B, S, N, N)`，数据类型为 float32。

    关键字参数：
        - **hc_eps** (float，可选) - 数值稳定项。默认值： ``1e-06``。

    返回：
        tuple[Tensor]，依次为 ``(grad_x, grad_phi, grad_alpha, grad_bias)`` 四个梯度。
        ``grad_x`` 与 ``x`` 形状一致并跟随 ``grad_hin`` 的 dtype；``grad_phi`` 与
        ``phi`` 一致，``grad_alpha`` 与 ``alpha`` 一致，``grad_bias`` 与 ``bias``
        一致，均为 float32。

    异常：
        - **TypeError** - ``hc_eps`` 无法转换为 float，或某个输入不是 Tensor。
        - **ValueError** - ``hc_eps`` 非有限。
        - **RuntimeError** - 原生算子不可用，或输入被原生层拒绝（dtype、形状，
          或文档所述的 ``N``/``C``/``sk_iter_count`` 约束），或原生调用失败。

    支持平台：
        ``Ascend``
