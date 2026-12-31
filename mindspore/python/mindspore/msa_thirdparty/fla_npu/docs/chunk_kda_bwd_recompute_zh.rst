fla_npu.ops.ascendc.chunk_kda_bwd_recompute
=============================================

.. py:function:: fla_npu.ops.ascendc.chunk_kda_bwd_recompute(q, k, v, g, beta, a, chunk_size, *, A_log=None, dt_bias=None, cu_seqlens=None, chunk_indices=None, use_gate_in_kernel=True, use_exp2=True, lower_bound=-5.0, input_layout="BNSD")

    使用已安装的 AscendC OPP 重算 KDA 反向保存的张量。该融合算子包含 safe-gate、chunk 内
    cumulative gate，以及 ``recompute_w_u_fwd`` 语义下的 ``w/u/qg/kg``；不计算 chunk 间状态递推，
    也不产生 ``h`` 或 ``v_new``。

    在每个 64 token 的分块内，令 ``x = g + dt_bias``：

    .. math::

        gate = lower\_bound \cdot \mathrm{sigmoid}(\exp(A\_log) x),\quad
        gk = \mathrm{cumsum}_{chunk}(gate) / \ln 2

    .. math::

        e_2 = \exp_2(gk),\quad qg = q_{hv} e_2,\quad
        kg = k_{hv}\exp_2(gk_{last} - gk),\quad
        w = A(k_{hv}\beta e_2),\quad u = A(v\beta)

    ``use_gate_in_kernel=False`` 时不公开写出 ``gk``，Python 返回该槽为 ``None``。GQA 时
    ``HV % HK == 0``，``q/k`` 在需要时展开到 ``HV``。``w/u`` 的矩阵乘按 BF16 Cube 语义计算。

    仅接入 Ascend PyNative；这是反向链路的原始前向重算阶段，本身不注册自动求导规则。
    ``npu_chunk_kda_bwd_recompute`` 是本函数的别名。公开 Python 返回顺序为
    ``(gk, w, u, qg, kg)``，而底层 ACLNN 的输出登记顺序是 ``w, u, qg, kg, gk``，适配层会重排。

    参数：
        - **q** (Tensor) - BF16 连续的 query，形状 ``(B, HK, T, 128)``。
        - **k** (Tensor) - BF16 连续的 key，形状与 ``q`` 相同。
        - **v** (Tensor) - BF16 连续的 value，形状 ``(B, HV, T, 128)``。
        - **g** (Tensor) - BF16 或 FP32 连续的 raw gate，形状 ``(B, HV, T, 128)``。
        - **beta** (Tensor) - BF16 或 FP32 连续的 delta 系数，形状 ``(B, HV, T)``。
        - **a** (Tensor) - BF16 连续的已保存三角系统解，形状 ``(B, HV, T, 64)``。
        - **chunk_size** (int) - 分块大小；上游算子固定支持 64。

    关键字参数：
        - **A_log** (Tensor，可选) - FP32 gate 参数，形状 ``(HV,)``；``use_gate_in_kernel=True``
          时由上游要求提供。默认值：``None``。
        - **dt_bias** (Tensor，可选) - FP32 gate bias，形状 ``(HV, 128)`` 或等价扁平视图。
          默认值：``None``。
        - **cu_seqlens** (Union[list[int], tuple[int], Tensor, None]，可选) - packed 输入的
          host 序列边界，须为递增累积长度。默认值：``None``。
        - **chunk_indices** (Union[list[int], tuple[int], Tensor, None]，可选) - host 端规范的
          sequence-major ``(seq_id, local_chunk_id)`` 对；变长时须与 ``cu_seqlens`` 同时提供。
          默认值：``None``。
        - **use_gate_in_kernel** (bool，可选) - 在 kernel 内计算 safe-gate 并返回 ``gk``；
          为 ``False`` 时返回的 ``gk`` 是 ``None``。默认值：``True``。
        - **use_exp2** (bool，可选) - 在 log2 域累计 gate。默认值：``True``。
        - **lower_bound** (float，可选) - safe-gate 下界，须位于 ``[-5.0, 0.0)``。
          默认值：``-5.0``。
        - **input_layout** (str，可选) - 仅接受 ``"BNSD"`` 或 ``"NTD"``。本算子只将该属性传给
          底层算子，不据此自动转置或重建张量视图。默认值：``"BNSD"``。

    返回：
        tuple，固定五项 ``(gk, w, u, qg, kg)``：

        - **gk** (Tensor 或 None) - FP32，形状与 ``g`` 相同；``use_gate_in_kernel=False`` 时为 None。
        - **w** (Tensor) - BF16，形状与 ``v`` 相同。
        - **u** (Tensor) - BF16，形状与 ``v`` 相同。
        - **qg** (Tensor) - BF16，形状与 ``g`` 相同。
        - **kg** (Tensor) - BF16，形状与 ``g`` 相同。

    异常：
        - **ValueError** - ``input_layout`` 不是 ``"BNSD"`` 或 ``"NTD"``。
        - **RuntimeError** - ``chunk_size`` 不等于 64，或 ``use_gate_in_kernel=True`` 时未提供
          ``A_log``。已安装的 fla_npu OPP 缺少 ``aclnnChunkKdaBwdRecompute``，或上游算子
          因 dtype/shape、可选参数组合或保留选项拒绝输入描述符时也会引发此异常。

    支持平台：
        ``Ascend``（已在 Ascend 910B 和 Ascend 950 上验证）

    请根据目标芯片选择并安装一种 ``fla_npu`` 正式版发行包（A2、A3 或 A5）。
    适配包在导入时检查安装数量和版本，要求版本不低于 ``26.10.0``。
    启动 Python 前，配置 CANN 并将 ``ASCEND_CUSTOM_OPP_PATH`` 指向配套 OPP。
    其中的 ``aclnnChunkKdaBwdRecomputeGetWorkspaceSize`` 必须包含 ``inputLayout`` 参数。
    若缺少该符号，调用时会报出 ``aclnnChunkKdaBwdRecomputeGetWorkspaceSize is unavailable``。
    适配层不修改或复制 OPP；Ascend MindSpore 构建将三方桥接统一编译为
    ``mindspore.msa_thirdparty._ms_ops`` 并随 wheel 发布，首次调用不触发 JIT 或编译器。

    示例：

    .. code-block:: python

        import mindspore as ms
        from fla_npu.ops.ascendc import chunk_kda_bwd_recompute

        ms.set_context(mode=ms.PYNATIVE_MODE)
        ms.set_device("Ascend", 0)
        q = ms.mint.zeros((1, 1, 64, 128), dtype=ms.bfloat16)
        g = ms.mint.zeros((1, 1, 64, 128), dtype=ms.bfloat16)
        beta = ms.mint.zeros((1, 1, 64), dtype=ms.bfloat16)
        a = ms.mint.zeros((1, 1, 64, 64), dtype=ms.bfloat16)
        a_log = ms.mint.zeros((1,), dtype=ms.float32)
        gk, w, u, qg, kg = chunk_kda_bwd_recompute(q, q, q, g, beta, a, 64, A_log=a_log)
        print(gk.shape, w.shape, u.shape, qg.shape, kg.shape)
