fla_npu.ops.ascendc.chunk_gated_delta_rule_bwd_dhu
=======================================

.. py:function:: fla_npu.ops.ascendc.chunk_gated_delta_rule_bwd_dhu(q, k, w, d_o, dv, scale, chunk_size, *, g=None, gK=None, h0=None, dht=None, cu_seqlens=None, chunk_indices=None, use_exp2=False, transpose_state_layout=False)

    沿时间轴反向扫描分块门控 delta 规则，计算各分块起始时刻的隐藏状态梯度、初始状态梯度
    以及叠加隐藏状态贡献后的 Value 梯度。``npu_chunk_gated_delta_rule_bwd_dhu`` 是本函数的别名。

    仅接入 Ascend PyNative。此底层反向阶段不注册自动求导规则，GDN 的反向链路由其他独立接口组成。

    参数：
        - **q** (Tensor) - 查询，形状为 ``(B, HK, T, 128)``。
        - **k** (Tensor) - Key，形状和数据类型与 ``q`` 相同。
        - **w** (Tensor) - 衰减权重，形状为 ``(B, HV, T, 128)``。
        - **d_o** (Tensor) - 前向输出的梯度，形状为 ``(B, HV, T, V)``。
        - **dv** (Tensor) - Value 的上游梯度，形状为 ``(B, HV, T, V)``。
        - **scale** (float) - 缩放系数，通常取 :math:`1/\sqrt{128}`。
        - **chunk_size** (int) - 分块大小，仅支持 64 或 128。

    关键字参数：
        - **g** (Tensor，可选) - 对数域 gate，形状为 ``(B, HV, T)``。``g`` 与 ``gK`` 必须二选一。
          默认值：``None``。
        - **gK** (Tensor，可选) - Key 维 gate，形状为 ``(B, HV, T, 128)``，使用时要求
          ``use_exp2=True``。默认值：``None``。
        - **h0** (Tensor，可选) - 初始状态，形状为 ``(N, HV, K, V)``，当
          ``transpose_state_layout`` 为 ``True`` 时为 ``(N, HV, V, K)``。仅当提供该张量时才返回
          初始状态梯度。默认值：``None``。
        - **dht** (Tensor，可选) - 末尾状态梯度，布局与 ``h0`` 相同。默认值：``None``。
        - **cu_seqlens** (Union[list[int], tuple[int], Tensor, None]，可选) - 变长序列偏移，
          首项为 0、末项为 T 且严格递增，要求 B = 1。默认值：``None``。
        - **chunk_indices** (Union[list[int], tuple[int], Tensor, None]，可选) - 展平的规范
          (sequence_id, local_chunk_id) 索引，须与 ``cu_seqlens`` 同时提供；仅提供 ``cu_seqlens``
          而省略该参数时算子会拒绝，与上游接口一致。默认值：``None``。
        - **use_exp2** (bool，可选) - 是否在 exp2 域施加 gate，提供 ``gK`` 时必须为 ``True``。
          默认值：``False``。
        - **transpose_state_layout** (bool，可选) - 状态最后两轴是否为 [V, K] 而非 [K, V]，
          仅影响 ``h0``、``dht`` 与返回的初始状态梯度。默认值：``False``。

    返回：
        tuple，依次为：

        - **dh** (Tensor) - 各分块起始时刻的隐藏状态梯度，形状为 ``(B, NT, HV, K, V)``。
        - **dh0** (Tensor 或 None) - 初始状态梯度，未提供 ``h0`` 时为 ``None``。
        - **dv2** (Tensor) - 叠加隐藏状态贡献后的 Value 梯度，形状为 ``(B, HV, T, V)``。

    异常：
        - **RuntimeError** - ``g`` 与 ``gK`` 同时提供或都未提供、使用 ``gK`` 时 ``use_exp2`` 为
          ``False``、维数或 ``chunk_size`` 非法，或 OPP 接口不可用、拒绝输入描述符。

    约束：
        - ``K`` 仅支持 128；``V`` 支持 128 或 256；``HV % HK == 0``。
        - 所有浮点输入须同为 ``float16`` 或 ``bfloat16``；``g`` 可为 ``float32`` 或与 ``q`` 同类型。
        - ``q``、``k``、``w``、``d_o``、``dv`` 的 ``B`` 与 ``T`` 必须一致；变长模式要求 ``B = 1``，
          且 ``cu_seqlens`` 与 ``chunk_indices`` 同时提供。

    支持平台：
        ``Ascend``

    使用前需要安装适合目标芯片的上游 wheel，并在 Python 启动前配置 CANN 环境。导入适配包时通过
    发行包元数据检查上游版本，要求仅安装 A2、A3、A5 发行包中的一种，且版本不低于 ``26.10.0``。
    此下限对应固定源码提交 ``131fd3e937bd7607e372cf80c1022a80ed5fb853`` 的
    ``26.10.0+main.dev131fd3e`` 构建版本线；仅比较版本号不保证源码提交、算子完整性或 ABI 一致。
    上游 wheel 的启动钩子通常会配置 ``ASCEND_CUSTOM_OPP_PATH``；运行时仍检查实际 ACLNN 接口。
    Ascend MindSpore 构建将三方适配包的 C++ 桥接统一编译为 ``mindspore.msa_thirdparty._ms_ops``
    扩展并随 wheel 发布，本算子注册在其 ``fla_npu`` 子模块中。首次调用仅导入该模块，不触发编译。
    已测试产物为 A2 26.10.0；A5 尚未实机验证。

    示例：

    .. code-block:: python

        import numpy as np
        import mindspore as ms
        from fla_npu.ops.ascendc import chunk_gated_delta_rule_bwd_dhu

        ms.set_context(mode=ms.PYNATIVE_MODE)
        ms.set_device("Ascend", 0)
        q = ms.Tensor(np.zeros((1, 2, 64, 128), np.float32), ms.bfloat16)
        w = ms.Tensor(np.zeros((1, 2, 64, 128), np.float32), ms.bfloat16)
        o = ms.Tensor(np.zeros((1, 2, 64, 128), np.float32), ms.bfloat16)
        g = ms.Tensor(np.zeros((1, 2, 64), np.float32), ms.float32)
        dh, dh0, dv2 = chunk_gated_delta_rule_bwd_dhu(q, q, w, o, o, 0.088, 64, g=g)
        print(dh.shape, dv2.shape)  # (1, 1, 2, 128, 128) (1, 2, 64, 128)
