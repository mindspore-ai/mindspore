fla_npu.ops.ascendc.causal_conv1d_bwd
=====================================

.. py:function:: fla_npu.ops.ascendc.causal_conv1d_bwd(x, y, weight, dy, initial_state=None, dht=None, *, query_start_loc=None, activation=0, input_layout="BSND")

    计算因果一维卷积的反向传播，返回输入梯度 ``dx``、权重梯度 ``dw``、偏置梯度 ``db``
    和初始状态梯度 ``dh0``。``npu_causal_conv1d_bwd`` 是本函数的别名。

    仅接入 Ascend PyNative。此接口是底层反向计算阶段，不注册自动求导规则；上游由
    ``causal_conv1d`` 的自动求导规则绑定本接口，调用方需自行提供前向预激活输出 ``y``
    和上游梯度 ``dy``。

    ``input_layout`` 只描述 ``y`` 和 ``dy`` 的物理排布；``x`` 和返回的 ``dx`` 始终使用
    逻辑 layout。该参数同时决定返回状态梯度按 batch 行（固定长度 layout）还是按序列段
    （``TND``/``NTD``）组织。

    参数：
        - **x** (Tensor) - 逻辑输入，FP16/BF16/FP32。固定长度为 ``(B, T, D)``，
          变长为 ``(totalTokens, D)``。BSND/TND 要求 ``D`` 为 16 的倍数；
          BNSD/NTD 要求 ``Dh`` 为 16 的倍数。
        - **y** (Union[Tensor, None]) - 前向预激活输出，物理排布由 ``input_layout``
          指定，shape 与 ``dy`` 相同。仅 ``activation=0`` 时可为 ``None``。
        - **weight** (Tensor) - 卷积权重，dtype 与 ``x`` 一致，形状为 ``(W, D)``。
        - **dy** (Tensor) - ``x`` 的输出梯度，dtype 与排布同 ``y``。
        - **initial_state** (Union[Tensor, None]，可选) - 初始卷积状态，逻辑形状为
          ``(B, W, D)``。默认值：``None``。
        - **dht** (Union[Tensor, None]，可选) - 最终卷积状态梯度，逻辑形状为
          ``(B, W, D)``。默认值：``None``。

    关键字参数：
        - **query_start_loc** (Union[list[int], tuple[int], Tensor, None]，可选) - 变长序列
          偏移，长度为 ``B + 1``，首项为 0、末项为 ``totalTokens`` 且单调不减。
          ``TND``/``NTD`` 下必填。默认值：``None``。
        - **activation** (int，可选) - ``0`` 表示不使用激活函数；``1`` 表示 SiLU；
          ``2`` 表示 Swish（当前与 SiLU 等价）。``1``/``2`` 时必须提供 ``y``。
          默认值：``0``。
        - **input_layout** (str，可选) - ``"BSND"``/``"BSH"`` 表示固定长度且 ``y``/``dy``
          为逻辑 layout；``"BNSD"`` 表示固定长度且 ``y``/``dy`` 为 ``(B, N, T, D/N)``；
          ``"TND"``/``"NTD"`` 表示变长序列，``y``/``dy`` 为逻辑或 ``(N, totalTokens, D/N)``
          排布。默认值：``"BSND"``。

    返回：
        tuple[Tensor]，``(dx, dw, db, dh0)``。``dx`` 与 ``x`` 的逻辑 shape 一致且 dtype
        同 ``x``；``dw`` 形状为 ``(W, D)``、``db`` 形状为 ``(D,)``，dtype 与输入一致；
        ``dh0`` 逻辑形状为 ``(B, W, D)``，dtype 同 ``x``。固定长度 layout 下 ``dh0`` 的
        首维为 batch 大小，``TND``/``NTD`` 下为序列段数。

    说明：
        ``dh0`` 只有在提供 **initial_state** 时才有定义。上游算子仅在
        ``initialStateOptional`` 非空时才写入 ``dh0``（kernel 的 ``hasDh0_`` 由
        ``dh0 != nullptr && useInitialState`` 决定）；省略 ``initial_state`` 时该输出
        不对应任何计算值。此时结果 tuple 仍按公开签名返回四项，但调用方不应读取或比较
        ``dh0``。上游固定的 ATK 主验收也据此只比较 ``(dx, dw, db)`` 三项。

    异常：
        - **RuntimeError** - ``activation`` 不是 0/1/2、启用激活但缺少 ``y``、
          ``TND``/``NTD`` 缺少 ``query_start_loc``、``input_layout`` 无效，或 OPP 接口
          不可用并拒绝输入描述符。

    支持平台：
        ``Ascend``

    使用前需要安装适合目标芯片的上游 wheel，并在 Python 启动前配置 CANN 环境。
    导入适配包时通过发行包元数据检查上游版本，要求仅安装 A2、A3、A5 发行包中的一种，且版本
    不低于 ``26.10.0``。缺包、版本过低、版本号无效或多个芯片发行包并存时抛出 ``ImportError``。
    此下限对应 HyperParallel 固定源码提交 ``131fd3e937bd7607e372cf80c1022a80ed5fb853`` 的
    ``26.10.0+main.dev131fd3e`` 构建版本线；仅比较版本号不保证源码提交、算子完整性或 ABI 一致。
    校验不导入上游 Python 代码或初始化框架。上游 wheel 的启动钩子通常会配置
    ``ASCEND_CUSTOM_OPP_PATH``；运行时仍检查实际 ACLNN 接口。适配层不通过元数据定位二进制产物，
    不修改 OPP 路径，不复制或重新编译上游产物。Ascend MindSpore 构建将三方适配包的 C++ 桥接统一编译为
    ``mindspore.msa_thirdparty._ms_ops`` 扩展并随 wheel 发布，本算子注册在其 ``fla_npu`` 子模块中。
    首次调用仅导入该模块，不触发编译，也不需要编译器或 Ninja。
    扩展须与 MindSpore、Python ABI 和机器架构匹配；仅有 Python 源码的 checkout 无法运行算子。
    各算子的 ACLNN 符号在调用时解析。
    已测试产物为 A2 26.10.0，本批在 Ascend910B3 / CANN 上验证 A2；A3/A5 尚未实机验证。

    示例：

    .. code-block:: python

        import numpy as np
        import mindspore as ms
        from fla_npu.ops.ascendc import causal_conv1d_bwd

        ms.set_context(mode=ms.PYNATIVE_MODE)
        ms.set_device("Ascend", 0)
        x = ms.Tensor(np.zeros((1, 8, 16), np.float32), ms.bfloat16)
        w = ms.Tensor(np.zeros((4, 16), np.float32), ms.bfloat16)
        dy = ms.Tensor(np.zeros((1, 8, 16), np.float32), ms.bfloat16)
        dx, dw, db, dh0 = causal_conv1d_bwd(x, None, w, dy)
        print(dx.shape, dw.shape, db.shape, dh0.shape)  # (1, 8, 16) (4, 16) (16,) (1, 4, 16)
