fla_npu.ops.ascendc.chunk_kda_fwd_finalize
=======================================

.. py:function:: fla_npu.ops.ascendc.chunk_kda_fwd_finalize(qg_scaled, aqk, v_new, h, *, output_layout="BSND", state_v_first=False, cu_seqlens=None, chunk_indices=None)

    计算 KDA 分块前向的 finalize 阶段。每个分块执行
    :math:`O = Q_g H + A_{qk} V_{new}`，分块大小为 64，K 和 V 均为 128。

    仅接入 Ascend PyNative。此底层阶段不注册自动求导规则，KDA 的反向阶段是独立接口。
    ``npu_chunk_kda_fwd_finalize`` 是本函数的别名。

    参数：
        - **qg_scaled** (Tensor) - BF16 缩放后的查询，形状为 ``(B, H, T, 128)``，
          packed 输入为 ``(H, T, 128)``。
        - **aqk** (Tensor) - BF16 分块注意力，前置维度与 ``qg_scaled`` 一致，末维为 64。
        - **v_new** (Tensor) - BF16 值张量，形状为 ``(B, H, T, 128)``。
          packed 场景也接受 ``(H, T, 128)``。
        - **h** (Tensor) - BF16 分块状态，形状为 ``(B, C, H, 128, 128)``。
          C 表示每个 batch 的块数，变长场景表示所有序列的总块数。

    关键字参数：
        - **output_layout** (str，可选) - batched 查询选择 ``"BSND"`` 或 ``"BNSD"``，
          packed 查询选择 ``"TND"`` 或 ``"NTD"``。默认值：``"BSND"``。
        - **state_v_first** (bool，可选) - 是否将状态的最后两个轴解释为 [V, K]，
          否则为 [K, V]。默认值：``False``。
        - **cu_seqlens** (Union[list[int], tuple[int], Tensor, None]，可选) - 严格递增的序列
          偏移，首项为 0，末项为 T。变长输入要求 B = 1。默认值：``None``。
        - **chunk_indices** (Union[list[int], tuple[int], Tensor, None]，可选) - 展平的规范
          (sequence_id, local_chunk_id) 索引。省略时根据 ``cu_seqlens`` 生成。默认值：``None``。

    返回：
        BF16 Tensor。BSND、BNSD、TND、NTD 分别返回 ``(B, T, H, 128)``、
        ``(B, H, T, 128)``、``(T, H, 128)``、``(H, T, 128)``。

    异常：
        - **RuntimeError** - 输出布局无效、查询的维数与布局不一致、OPP 接口不可用，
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
    已测试产物为 A2 26.10.0，环境为 Ascend910B3 / CANN 9.0.0；A3/A5 尚未实机验证。

    示例：

    .. code-block:: python

        import numpy as np
        import mindspore as ms
        from fla_npu.ops.ascendc import chunk_kda_fwd_finalize

        ms.set_context(mode=ms.PYNATIVE_MODE)
        ms.set_device("Ascend", 0)
        q = ms.Tensor(np.zeros((1, 1, 64, 128), np.float32), ms.bfloat16)
        a = ms.Tensor(np.zeros((1, 1, 64, 64), np.float32), ms.bfloat16)
        h = ms.Tensor(np.zeros((1, 1, 1, 128, 128), np.float32), ms.bfloat16)
        out = chunk_kda_fwd_finalize(q, a, q, h)
        print(out.shape)  # (1, 64, 1, 128)
