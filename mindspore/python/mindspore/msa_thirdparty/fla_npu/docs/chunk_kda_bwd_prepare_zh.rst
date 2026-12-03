fla_npu.ops.ascendc.chunk_kda_bwd_prepare
=========================================

.. py:function:: fla_npu.ops.ascendc.chunk_kda_bwd_prepare(aqk, v_new, d_o, h, *, scale, layout, chunk_size=64, state_v_first=False, cu_seqlens=None, chunk_indices=None)

    使用已安装的 AscendC OPP 计算 KDA 反向的第一个阶段。每个 64 token 的分块得到部分梯度

    .. math::

        d_{aqk} = \mathrm{tril}(d_o \, v_{new}^{T}) \cdot scale, \quad
        dv = a_{qk}^{T} d_o, \quad
        dq_{raw} = d_o \, h^{T}

    ``d_aqk`` 和 ``dq_raw`` 为 FP32，``dv`` 为 BF16，三路输出均为连续的 head-major 布局。
    key 与 value 维度固定为 64 和 128，分块大小固定为 64。
    ``state_v_first=True`` 时 ``dq_raw`` 改为 ``d_o @ h``。

    仅接入 Ascend PyNative。此阶段是反向链路的原始前向计算，本身不注册自动求导规则。
    ``npu_chunk_kda_bwd_prepare`` 是本函数的别名。

    参数：
        - **aqk** (Tensor) - BF16 连续的三角掩码分块注意力。rank 4 为 ``(B, H, T, 64)`` 或
          ``(B, T, H, 64)``；packed 输入为 ``(H, T, 64)`` 或 ``(T, H, 64)``。
        - **v_new** (Tensor) - BF16 连续的值张量，前置维度与 ``aqk`` 一致，末维为 128。
        - **d_o** (Tensor) - BF16 连续的输出梯度，前置维度与 ``aqk`` 一致，末维为 128。
        - **h** (Tensor) - BF16 分块状态，形状为 ``(B, C, H, 128, 128)``，packed 输入为
          ``(C, H, 128, 128)``。C 表示每个 batch 的块数 ``ceil(T/64)``，或所有 packed
          序列的 ``ceil(seq_len/64)`` 之和。

    关键字参数：
        - **scale** (float) - 作用在 ``d_aqk`` 上的有限缩放因子。必选。
        - **layout** (str) - ``"BNSD"``、``"BSND"``、``"NTD"`` 或 ``"TND"``。必选。布局只决定
          维数和轴序，是否变长由 ``cu_seqlens`` 决定。
        - **chunk_size** (int，可选) - 分块大小，固定为 64。默认值：``64``。
        - **state_v_first** (bool，可选) - 是否将状态的最后两个轴解释为 [V, K]，否则为 [K, V]。
          默认值：``False``。
        - **cu_seqlens** (Union[list[int], tuple[int], Tensor, None]，可选) - 序列偏移，首项为 0，
          末项为 T。变长输入要求 B = 1。默认值：``None``。
        - **chunk_indices** (Union[list[int], tuple[int], Tensor, None]，可选) - 展平的规范
          (sequence_id, local_chunk_id) 索引。省略时由算子根据 ``cu_seqlens`` 生成；
          不能在没有 ``cu_seqlens`` 时单独传入。默认值：``None``。

    返回：
        tuple[Tensor]，head-major 的 ``(d_aqk, dv, dq_raw)``。形状分别为
        ``(..., T, 64)``、``(..., T, 128)``、``(..., T, 128)``；输入为 token-major 布局时
        输出仍为 head-major。

    异常：
        - **RuntimeError** - 布局与输入维数不匹配、``chunk_size`` 不是 64、``scale`` 不是有限值、
          单独传入 ``chunk_indices`` 而没有 ``cu_seqlens``、元数据不是规范形式、OPP 接口不可用，
          或上游算子拒绝输入描述符。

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
    本算子固定的上游产物为 A2 ``flash-linear-attention-npu-a2==26.10.0``，只包含 ascend910b
    kernel；A2 实机结果需按本轮验证记录确认。上游在 ``op_def`` 中登记了 ascend950（A5），但该
    A2 发行包未携带 ascend950 kernel，且上游 tiling 目前只开放 A5 的定长 BNSD 与变长 NTD，
    其余组合会被上游拒绝。A5 按“已接入未实测”记录，不代表已验证支持。

    示例：

    .. code-block:: python

        import numpy as np
        import mindspore as ms
        from fla_npu.ops.ascendc import chunk_kda_bwd_prepare

        ms.set_context(mode=ms.PYNATIVE_MODE)
        ms.set_device("Ascend", 0)
        a = ms.Tensor(np.zeros((1, 1, 64, 64), np.float32), ms.bfloat16)
        v = ms.Tensor(np.zeros((1, 1, 64, 128), np.float32), ms.bfloat16)
        h = ms.Tensor(np.zeros((1, 1, 1, 128, 128), np.float32), ms.bfloat16)
        d_aqk, dv, dq_raw = chunk_kda_bwd_prepare(a, v, v, h, scale=0.125, layout="BNSD")
        print(d_aqk.shape, dv.shape, dq_raw.shape)
