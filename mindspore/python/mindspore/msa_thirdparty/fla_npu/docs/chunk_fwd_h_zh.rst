fla_npu.ops.ascendc.chunk_fwd_h
================================

.. py:function:: fla_npu.ops.ascendc.chunk_fwd_h(k, w, u, *, g=None, gk=None, initial_state=None, output_final_state=False, chunk_size=64, save_new_value=True, cu_seqlens=None, chunk_indices=None, use_exp2=False, state_v_first=False)

    计算 GDN/KDA 分块前向的块内状态 ``h`` 与重算后的 ``v_new``。每个分块先写出进入该块的状态
    ``h``，再由 :math:`v_{new} = u - w H` 得到 ``v_new``，随后用 ``g`` 或 ``gk`` 更新状态。
    分块大小为 64，K 和 V 均为 128。

    仅接入 Ascend PyNative。此底层前向阶段不注册自动求导规则，GDN/KDA 的反向是独立公开接口。
    运行前必须将兼容的 fla_npu OPP 配置到 ``ASCEND_CUSTOM_OPP_PATH``；共享 C++ 桥接随
    MindSpore 预编译，并在首次调用时加载。``npu_chunk_fwd_h`` 是本函数的别名。

    参数：
        - **k** (Tensor) - BF16 key，形状为 ``(B, HK, T, 128)``。gk 模式下 ``k`` 是已准备好的
          ``kg``，其 head 数与 HV 相同。
        - **w** (Tensor) - BF16 key，形状为 ``(B, HV, T, 128)``。
        - **u** (Tensor) - BF16 value，形状为 ``(B, HV, T, 128)``。

    关键字参数：
        - **g** (Tensor，可选) - BF16 或 FP32 标量门，形状为 ``(B, HV, T)``，要求
          ``HV >= HK`` 且 ``HV % HK == 0``。与 ``gk`` 必须且只能提供一个。默认值：``None``。
        - **gk** (Tensor，可选) - BF16 或 FP32 逐 key 门，形状为 ``(B, HV, T, 128)``，
          要求 ``HK == HV``。默认值：``None``。
        - **initial_state** (Tensor，可选) - BF16 或 FP32 初始状态，形状为
          ``(N, HV, K, V)``；``state_v_first=True`` 时为 ``(N, HV, V, K)``。默认值：``None``。
        - **output_final_state** (bool，可选) - 是否同时返回最终状态。默认值：``False``。
        - **chunk_size** (int，可选) - 必须为 64。默认值：``64``。
        - **save_new_value** (bool，可选) - 保留参数，必须为 True。默认值：``True``。
        - **cu_seqlens** (Union[list[int], tuple[int], Tensor, None]，可选) - 从 0 到 T 的严格
          递增序列偏移；变长输入要求 B = 1。默认值：``None``。
        - **chunk_indices** (Union[list[int], tuple[int], Tensor, None]，可选) - 展平的规范
          (sequence_id, local_chunk_id) 索引；省略时根据 ``cu_seqlens`` 生成。默认值：``None``。
        - **use_exp2** (bool，可选) - 门计算使用 ``exp2`` 代替 ``exp``。默认值：``False``。
        - **state_v_first** (bool，可选) - 将状态最后两轴解释为 ``[V, K]`` 而非 ``[K, V]``。
          默认值：``False``。

    返回：
        tuple，包含 ``(h, v_new, final_state)``。``h`` 为 BF16，形状
        ``(B, C, HV, K, V)``（``state_v_first=True`` 时为 ``V, K``）；
        ``v_new`` 为 BF16，形状 ``(B, HV, T, V)``；
        ``final_state`` 与 ``h`` 使用相同状态轴顺序，并仅在
        ``output_final_state=True`` 时返回，否则为 ``None``。

    异常：
        - **RuntimeError** - ``g`` 与 ``gk`` 不是二选一、输入 dtype 或形状不符合契约、
          ``chunk_size`` 不为 64，或 OPP 不可用/拒绝输入描述符。

    支持平台：
        ``Ascend``

    样例：

    .. code-block::

        >>> import numpy as np
        >>> import mindspore as ms
        >>> from fla_npu.ops.ascendc import chunk_fwd_h
        >>> ms.set_context(mode=ms.PYNATIVE_MODE)
        >>> ms.set_device("Ascend", 0)
        >>> k = ms.Tensor(np.zeros((1, 1, 64, 128), np.float32) * 0.05, ms.bfloat16)
        >>> w = ms.Tensor(np.zeros((1, 1, 64, 128), np.float32) * 0.05, ms.bfloat16)
        >>> u = ms.Tensor(np.zeros((1, 1, 64, 128), np.float32) * 0.05, ms.bfloat16)
        >>> g = ms.Tensor(np.zeros((1, 1, 64), np.float32) - 0.5, ms.float32)
        >>> h, v_new, final_state = chunk_fwd_h(k, w, u, g=g)
        >>> print(h.shape, v_new.shape, final_state)
        (1, 1, 1, 128, 128) (1, 1, 64, 128) None
