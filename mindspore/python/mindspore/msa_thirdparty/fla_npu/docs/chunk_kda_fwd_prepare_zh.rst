fla_npu.ops.ascendc.chunk_kda_fwd_prepare
========================================

.. py:function:: fla_npu.ops.ascendc.chunk_kda_fwd_prepare(q, k, v, g, beta, scale, chunk_size=64, *, layout="BSND", cu_seqlens=None, chunk_indices=None, safe_gate=False, lower_bound=None, use_gate_in_kernel=False, A_log=None, dt_bias=None, epsilon=1e-6, use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False, use_exp2=True, backward_mode="save")

    计算 KDA 分块前向的 prepare 阶段：Q/K 归一化、gate 前缀和、chunk 内三角系统准备
    与 Post-WU 乘积。该接口只负责 prepare 边界，chunk 间状态递推与最终 attention
    输出是独立的 ``chunk_kda_fwd_finalize`` 阶段。

    仅接入 Ascend PyNative。此底层阶段不注册自动求导规则，KDA 的反向阶段是独立接口。
    ``npu_chunk_kda_fwd_prepare`` 是本函数的别名。

    参数：
        - **q** (Tensor) - BF16 查询。BNSD 为 ``(B, HK, T, 128)``，BSND 为
          ``(B, T, HK, 128)``，NTD 为 ``(HK, T, 128)``，TND 为 ``(T, HK, 128)``。
        - **k** (Tensor) - BF16 键，形状与 ``q`` 完全相同。
        - **v** (Tensor) - BF16 值，value 头数为 ``HV``，末维为 128。
        - **g** (Tensor) - BF16 或 FP32 gate 输入，跟随 ``layout``，末维为 128。
        - **beta** (Tensor) - BF16 或 FP32 beta，跟随 ``layout``，比 ``g`` 少末维。
        - **scale** (float) - 查询缩放系数。

    关键字参数：
        - **chunk_size** (int，可选) - 固定为 64。默认值：``64``。
        - **layout** (str，可选) - rank-4 输入使用 ``"BNSD"`` 或 ``"BSND"``，packed
          rank-3 输入使用 ``"NTD"`` 或 ``"TND"``。默认值：``"BSND"``。
        - **cu_seqlens** (Union[list[int], tuple[int], Tensor, None]，可选) - 非递减序列
          偏移，首项为 0、末项为 T。rank-4 变长输入要求 B = 1。默认值：``None``。
        - **chunk_indices** (Union[list[int], tuple[int], Tensor, None]，可选) - 规范的
          (sequence_id, local_chunk_id) 扁平序列，省略时根据 ``cu_seqlens`` 生成。
          默认值：``None``。
        - **safe_gate** (bool，可选) - 是否使用有界 safe gate 形式，要求
          ``use_gate_in_kernel=True``。默认值：``False``。
        - **lower_bound** (Union[float, None]，可选) - safe gate 的下界，省略时为 -5.0。
          默认值：``None``。
        - **use_gate_in_kernel** (bool，可选) - 是否在 kernel 内计算 gate，需要 ``A_log``。
          默认值：``False``。
        - **A_log** (Union[Tensor, None]，可选) - FP32 gate 对数尺度，形状 ``(HV,)``。
          默认值：``None``。
        - **dt_bias** (Union[Tensor, None]，可选) - FP32 展平偏置，形状 ``(HV * 128,)``。
          默认值：``None``。
        - **epsilon** (float，可选) - 归一化稳定项。默认值：``1e-6``。
        - **use_qk_l2norm_in_kernel** (bool，可选) - 是否在 kernel 内归一化 q/k。
          默认值：``False``。
        - **use_beta_sigmoid_in_kernel** (bool，可选) - 是否在 kernel 内对 beta 取 sigmoid。
          默认值：``False``。
        - **allow_neg_eigval** (bool，可选) - 将 sigmoid beta 乘 2，要求
          ``use_beta_sigmoid_in_kernel=True``。默认值：``False``。
        - **use_exp2** (bool，可选) - 是否选用以 2 为底的指数域。默认值：``True``。
        - **backward_mode** (str，可选) - 选择真正写出的输出槽，取 ``"none"``、
          ``"forward"``、``"recompute"`` 或 ``"save"``。默认值：``"save"``。

    返回：
        tuple，固定 13 个槽位，顺序为
        ``(gk, Aqk, Akk, w, u, qg, kg, qg_scaled, q_hat, k_hat, q_rstd, k_rstd, beta_eff)``。
        未被 ``backward_mode`` 选中的槽返回 ``None``；所有输出始终为 head-major，
        与 ``layout`` 无关。

    异常：
        - **ValueError** - ``layout`` 未知或与输入 rank 不匹配，只给 ``chunk_indices``
          而未给 ``cu_seqlens``，或输出槽组合不是四档之一。
        - **RuntimeError** - OPP 不可用或拒绝张量描述符。

    支持平台：
        ``Ascend``

    样例：
        >>> import numpy as np
        >>> import mindspore as ms
        >>> from fla_npu.ops.ascendc import chunk_kda_fwd_prepare
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> q = ms.Tensor(np.zeros((1, 1, 64, 128), np.float32), ms.bfloat16)
        >>> beta = ms.Tensor(np.zeros((1, 1, 64), np.float32), ms.bfloat16)
        >>> outs = chunk_kda_fwd_prepare(q, q, q, q, beta, 1.0, layout="BNSD")
        >>> print(len(outs), outs[0].shape)
        13 (1, 1, 64, 128)
