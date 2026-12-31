cann_ops_transformer.text_gated_residual
========================================

.. py:function:: cann_ops_transformer.text_gated_residual(x, w_down, w_up, w_gate=None, channels=4, gamma=None, eps=1e-6)

    在 Ascend 上执行融合的 TextGatedResidual 计算。输入 ``x`` 的 shape 为
    :math:`(B, S, D)`，按 ``channels`` 个通道分组（每组隐藏维 :math:`H = D / C`），
    逐通道做 RMSNorm 后经低秩下投影、SiLU 与 Sigmoid 门控上投影，最后按通道加权混合；
    可选返回用于残差注入的第二路门控结果：

    .. math::

        xNorm_c &= (1 + \gamma) \cdot x_c \cdot \mathrm{invRms}_c \\
        a &= \mathrm{SiLU}\left(\frac{xNorm \cdot w_{down}^{T}}{C}\right) \\
        gate &= \sigma\left(a \cdot w_{up}^{T}\right) \\
        mixed &= \frac{1}{C}\sum_{c=0}^{C-1} gate_c \cdot xNorm_c \\
        inject &= 2\,\sigma\left(\frac{xNorm \cdot w_{gate}^{T}}{C}\right)

    .. note::
        Ascend PyNative 支持通过 ``aclnnTextGatedResidualGrad`` 计算一阶梯度，
        前向内部保存 ``inv_rms``（float32）、``down_pre_act`` 与 ``up_pre_act``
        三个反向缓存，反向按输入是否要求梯度返回对应梯度；不支持高阶梯度。
        关闭梯度记录或所有输入均无需梯度时，仅执行前向计算。
        芯片相关的 ``C`` / ``H`` / ``R`` 以及反向 workspace 上限由已安装的
        CANN ops-transformer 原生包校验，Python 包装 wheel 不提供该内核；
        已发布的 CANN ops-transformer 9.3.0-beta.2 仅在 Ascend 950 上提供该算子的内核二进制。
        共享 MSAdapter 桥接库随 MindSpore 预编译，首次调用时加载，不执行 JIT。

    参数：
        - **x** (Tensor) - float16 或 bfloat16 的输入，shape 为 :math:`(B, S, D)`。
        - **w_down** (Tensor) - float16 或 bfloat16 的下投影权重，shape 为
          :math:`(R, D)`，dtype 必须与 ``x`` 一致。
        - **w_up** (Tensor) - float16 或 bfloat16 的上投影权重，shape 为
          :math:`(D, R)`，dtype 必须与 ``x`` 一致。
        - **w_gate** (Union[Tensor, None], 可选) - float16 或 bfloat16 的注入权重，
          shape 为 :math:`(C, D)`，dtype 必须与 ``x`` 一致。默认 ``None``。
        - **channels** (int, 可选) - 通道数 ``C``，需能整除 ``D``。默认 ``4``。
        - **gamma** (Union[Tensor, None], 可选) - float32 的 RMSNorm 原始权重，
          shape 为 :math:`(D,)`，计算时按 ``1 + gamma`` 生效。默认 ``None``。
        - **eps** (float, 可选) - 有限非负、可用 float32 表示的 RMS 稳定项（不接受 ``bool``）。默认 ``1e-6``。

    返回：
        Union[Tensor, Tuple[Tensor, Tensor]]，``w_gate`` 为 ``None`` 时返回
        :math:`(B, S, H)` 的 ``mixed``；否则返回 ``(mixed, inject)``，其中
        ``inject`` 的 shape 为 :math:`(B, S, C)`。输出 dtype 与 ``x`` 一致。

    异常：
        - **TypeError** - dtype 不在文档范围内，或张量 dtype 与 ``x`` / ``float32`` 要求不一致。
        - **ValueError** - 秩、shape、``channels`` 或 ``eps`` 违反算子约束。
        - **RuntimeError** - 共享桥接库或已安装的 CANN 算子不可用，或原生算子拒绝芯片专属约束。

    支持平台：
        ``Ascend``
