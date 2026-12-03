fla_npu.ops.ascendc.chunk_kda_bwd_finalize
==========================================

.. py:function:: fla_npu.ops.ascendc.chunk_kda_bwd_finalize(q, k, v, gk, raw_g, beta, a_log, dt_bias, akk, v_new, h, dh, dv_scan, d_aqk, dq_raw, *, scale, lower_bound=-5.0, chunk_size=64, safe_gate=True, use_gate_in_kernel=True, use_exp2=True, state_v_first=False, q_rstd=None, k_rstd=None, cu_seqlens=None, chunk_indices=None, use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False, output_layout=None)

    计算 KDA 分块反向的 finalize 阶段，把 Prepare 与 Dhu 的结果合并为 Q/K/V、
    beta 和 gate 梯度，以及 ``a_log``/``dt_bias`` 参数梯度。分块大小为 64，K 和 V 均为 128。

    仅接入 Ascend PyNative。此底层阶段不注册自动求导规则，返回的 ``d_a_log``/``d_dt_bias``
    是普通张量。``npu_chunk_kda_bwd_finalize`` 是本函数的别名。
    ``raw_g`` 与 ``beta`` 独立接受 BF16 或 FP32，对应梯度跟随各自输入 dtype；
    ``a_log``/``dt_bias`` 及其梯度固定为 FP32。A5 上 ``use_beta_sigmoid_in_kernel`` 保留不可用，
    必须保持 ``False``。

    参数：
        - **q** (Tensor) - BF16 查询，形状为 ``(B, H, T, 128)``，packed 输入为
          ``(H, T, 128)``。
        - **k** (Tensor) - BF16 键，前置维度与 ``q`` 一致，末维为 128。
        - **v** (Tensor) - BF16 值，形状与 ``q`` 一致。
        - **gk** (Tensor) - FP32 累积 gate，形状与 ``q`` 一致。
        - **raw_g** (Tensor) - BF16 或 FP32 原始 gate，形状与 ``q`` 一致。
        - **beta** (Tensor) - BF16 或 FP32 衰减参数，形状为 ``(B, H, T)`` 或 ``(H, T)``。
        - **a_log** (Tensor) - FP32 gate 参数，形状为 ``(H,)``。
        - **dt_bias** (Tensor) - FP32 gate 偏置，形状为 ``(H, 128)``。
        - **akk** (Tensor) - BF16 分块中间量，末维为 64。
        - **v_new** (Tensor) - BF16 变换后的值，形状与 ``q`` 一致。
        - **h** (Tensor) - BF16 前向状态，K 优先（NT-first），形状为 ``(B, C, H, 128, 128)``。
        - **dh** (Tensor) - BF16 状态梯度，形状与 ``h`` 一致。
        - **dv_scan** (Tensor) - BF16 状态扫描梯度，形状与 ``q`` 一致。
        - **d_aqk** (Tensor) - FP32 分块注意力梯度，末维为 64。
        - **dq_raw** (Tensor) - FP32 原始查询梯度，形状与 ``q`` 一致。

    关键字参数：
        - **scale** (float) - 注意力缩放系数。必填。
        - **lower_bound** (float，可选) - gate 下界，取值范围为 :math:`[-5, 0)`。
          默认值：``-5.0``。
        - **chunk_size** (int，可选) - 分块大小，必须为 64。默认值：``64``。
        - **safe_gate** (bool，可选) - 是否使用安全 gate 形式。默认值：``True``。
        - **use_gate_in_kernel** (bool，可选) - 是否在 kernel 内计算 gate。默认值：``True``。
        - **use_exp2** (bool，可选) - 是否使用 exp2 计算 gate。默认值：``True``。
        - **state_v_first** (bool，可选) - 状态最后两个轴是否为 ``[V, K]``，必须为 ``False``。
          默认值：``False``。
        - **q_rstd** (Tensor，可选) - FP32 归一化统计量，必须与 ``k_rstd`` 成对提供。
          默认值：``None``。
        - **k_rstd** (Tensor，可选) - FP32 归一化统计量，必须与 ``q_rstd`` 成对提供。
          默认值：``None``。
        - **cu_seqlens** (Union[list[int], tuple[int], Tensor, None]，可选) - packed 序列的
          严格递增偏移。默认值：``None``。
        - **chunk_indices** (Union[list[int], tuple[int], Tensor, None]，可选) - 规范的
          (sequence, local chunk) 索引，省略时根据 ``cu_seqlens`` 生成。默认值：``None``。
        - **use_beta_sigmoid_in_kernel** (bool，可选) - A5 保留项，必须保持 ``False``。
          默认值：``False``。
        - **allow_neg_eigval** (bool，可选) - 需要 beta sigmoid 路径。默认值：``False``。
        - **output_layout** (str，可选) - batched 输入选择 ``"BNSD"`` 或 ``"BSND"``，
          packed 输入选择 ``"NTD"`` 或 ``"TND"``。rank 4 缺省为 ``"BNSD"``，
          rank 3 缺省为 ``"NTD"``。

    返回：
        tuple[Tensor]，按 ``(dq, dk, dv, d_beta, d_g, d_a_log, d_dt_bias)`` 顺序返回七个梯度。
        ``dq``/``dk``/``dv`` 为 BF16，按 ``output_layout`` 排布；``d_beta`` 跟随 ``beta``
        并省略末维；``d_g`` 跟随 ``raw_g`` 且按 ``output_layout`` 排布；``d_a_log``/
        ``d_dt_bias`` 为 FP32。

    异常：
        - **ValueError** - 输出布局与输入维数不一致、``allow_neg_eigval`` 未配合 beta sigmoid
          路径、仅提供 ``q_rstd``/``k_rstd`` 之一、``chunk_indices`` 缺少 ``cu_seqlens``、
          ``chunk_size`` 不是 64、``lower_bound`` 超出 :math:`[-5, 0)`，或 ``q`` 的维数不是 3 或 4。
        - **RuntimeError** - OPP 接口不可用，或上游算子拒绝输入描述符。

    支持平台：
        ``Ascend``

    使用前需要安装适合目标芯片的上游 wheel，并在 Python 启动前配置 CANN 环境。
    导入 fla_npu 适配包时通过发行包元数据检查上游版本，要求仅安装 A2、A3、A5 发行包中的一种，
    且版本不低于 ``26.10.0``。缺包、版本过低、版本号无效或多个芯片发行包并存时抛出
    ``ImportError``。此下限对应 HyperParallel 固定源码提交
    ``131fd3e937bd7607e372cf80c1022a80ed5fb853`` 的 ``26.10.0+main.dev131fd3e`` 构建版本线；
    仅比较版本号不保证源码提交、算子完整性或 ABI 一致。校验不导入上游 Python 代码或初始化框架。
    上游 wheel 的启动钩子通常会配置 ``ASCEND_CUSTOM_OPP_PATH``；运行时仍检查实际 ACLNN 接口。
    适配层不通过元数据定位二进制产物，不修改 OPP 路径，不复制或重新编译上游产物。
    Ascend MindSpore 构建将三方适配包的 C++ 桥接统一编译为 ``mindspore.msa_thirdparty._ms_ops``
    扩展并随 wheel 发布，本算子注册在其 ``fla_npu`` 子模块中。首次调用仅导入该模块，不触发编译，
    也不需要编译器或 Ninja。扩展须与 MindSpore、Python ABI 和机器架构匹配；仅有 Python 源码的
    checkout 无法运行算子。各算子的 ACLNN 符号在调用时解析。

    数值验收以同一输入下真实 ``torch_npu`` 与 MSAdapter 的双端对比为准。固定上游
    ``tests/atk/chunk_kda_bwd_finalize`` 目前是 Phase A 资产：其 CPU 参考实现返回全零，仅描述
    ABI 顺序、shape 与 dtype，不能作为数值 golden。A2 实机结果见算子 PR 的测试记录；
    A5 仅声明上游 op_def，安装的 A2 wheel 只携带 ascend910b kernel，尚未实机验证。

    示例：

    .. code-block:: python

        import numpy as np
        import mindspore as ms
        from fla_npu.ops.ascendc import chunk_kda_bwd_finalize

        ms.set_context(mode=ms.PYNATIVE_MODE)
        ms.set_device("Ascend", 0)


        def bf16(shape):
            return ms.Tensor(np.zeros(shape, np.float32), ms.bfloat16)


        q = k = v = bf16((1, 1, 64, 128))
        h = bf16((1, 1, 1, 128, 128))
        grads = chunk_kda_bwd_finalize(
            q, k, v, ms.Tensor(np.zeros((1, 1, 64, 128), np.float32)), bf16((1, 1, 64, 128)),
            bf16((1, 1, 64)), ms.Tensor(np.zeros((1,), np.float32)),
            ms.Tensor(np.zeros((1, 128), np.float32)), bf16((1, 1, 64, 64)), v, h, h, v,
            ms.Tensor(np.zeros((1, 1, 64, 64), np.float32)),
            ms.Tensor(np.zeros((1, 1, 64, 128), np.float32)),
            scale=0.125)
        print(len(grads))  # 7
