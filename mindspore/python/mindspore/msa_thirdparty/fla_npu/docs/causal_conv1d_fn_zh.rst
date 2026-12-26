fla_npu.ops.ascendc.causal_conv1d_fn
====================================

.. py:function:: fla_npu.ops.ascendc.causal_conv1d_fn(x, weight, bias, conv_states=None, query_start_loc=None, cache_indices=None, has_initial_state=None, activation='silu', pad_slot_id=-1, null_block_id=0, block_idx_first_scheduled_token=None, block_idx_last_scheduled_token=None, initial_state_idx=None, num_computed_tokens=None, block_size_to_align=0, metadata=None, validate_data=False, *, query_start_loc_cpu=None, cache_indices_cpu=None, has_initial_state_cpu=None, head_num=0)

    对 dim-last 的输入做因果一维卷积（FN/prefill 阶段），并把尾部 rollout 到
    ``conv_states``。

    仅接入 Ascend PyNative。此底层前向阶段不注册自动求导规则；上游反向通过独立的
    ``causal_conv1d_bwd`` 算子提供。``conv_states`` 会被原地写入，且不能要求梯度。
    ``npu_causal_conv1d_fn`` 是本函数的别名。

    需要在 MindSpore 初始化前把匹配的 fla_npu OPP 配置到 ``ASCEND_CUSTOM_OPP_PATH``；
    共享 C++ 桥接随 MindSpore 预编译并在首次调用时加载。

    参数：
        - **x** (Tensor) - FP16/BF16 输入，packed 序列为 ``(T, D)``，定长批为
          ``(B, S, D)``。
        - **weight** (Tensor) - FP16/BF16 卷积权重，形状 ``(W, D)``，``W`` 为 2、3 或 4，
          ``D`` 需为 16 的倍数。
        - **bias** (Union[Tensor, None]) - 可选 FP16/BF16 偏置，形状 ``(D,)``。
        - **conv_states** (Union[Tensor, None]，可选) - FP16/BF16 状态行，形状
          ``(N, L, D)``，``L >= W - 1``。省略时按零历史计算。默认值：``None``。

    关键字参数：
        - **query_start_loc** (Union[Tensor, None]，可选) - INT32 设备序列偏移，长度为
          ``B + 1``；2 维 ``x`` 必须提供。默认值：``None``。
        - **cache_indices** (Union[Tensor, None]，可选) - INT32 设备状态行索引，长度为
          ``B``。默认值：``None``。
        - **has_initial_state** (Union[Tensor, None]，可选) - BOOL/INT32 设备标记，长度为
          ``B``，选择哪些行从历史开始。默认值：``None``。
        - **activation** (Union[str, None]，可选) - ``"silu"``、``"swish"`` 或 ``"none"``，
          ``None`` 同样表示不做激活。默认值：``"silu"``。
        - **pad_slot_id** (int，可选) - FN 跳过的 padding 行。默认值：``-1``。
        - **null_block_id** (Union[int, None]，可选) - 非负时跳过保留的 null block 行；
          ``None`` 关闭该过滤。默认值：``0``。
        - **block_idx_first_scheduled_token** (Union[Tensor, None]，可选) - 不支持的
          block-cache 调度输入。默认值：``None``。
        - **block_idx_last_scheduled_token** (Union[Tensor, None]，可选) - 不支持的
          block-cache 调度输入。默认值：``None``。
        - **initial_state_idx** (Union[Tensor, None]，可选) - 不支持的 block-cache 调度输入。
          默认值：``None``。
        - **num_computed_tokens** (Union[Tensor, None]，可选) - 不支持的 APC 输入。
          默认值：``None``。
        - **block_size_to_align** (int，可选) - 不支持的参数，仅接受 0。默认值：``0``。
        - **metadata** (object，可选) - 不支持的调度元数据对象。默认值：``None``。
        - **validate_data** (bool，可选) - 仅为签名兼容保留；算子自行校验输入。
          默认值：``False``。
        - **query_start_loc_cpu** (Union[list[int], tuple[int], Tensor, None]，可选) -
          ``query_start_loc`` 的 host 副本，替代设备 Tensor 使用。默认值：``None``。
        - **cache_indices_cpu** (Union[list[int], tuple[int], Tensor, None]，可选) -
          ``cache_indices`` 的 host 副本。默认值：``None``。
        - **has_initial_state_cpu** (Union[list[int], tuple[int], Tensor, None]，可选) -
          ``has_initial_state`` 的 host 副本。默认值：``None``。
        - **head_num** (int，可选) - 正数返回分头视图 ``(B, head_num, S, D / head_num)``
          或 ``(head_num, T, D / head_num)``；``head_num`` 需整除 ``D``，且每头维数为
          16 的倍数。默认值：``0``。

    返回：
        FP16/BF16 Tensor。``head_num`` 为 0 时形状与 ``x`` 相同，否则返回分头形状。

    异常：
        - **ValueError** - ``activation`` 不是受支持的名称，``weight``/``conv_states``
          结构或 ``x`` 的形状、``head_num`` 不满足契约，或 3 维 ``x`` 传入了
          ``query_start_loc``。
        - **TypeError** - ``weight``/``bias``/``conv_states`` 的 dtype 与 ``x`` 不一致。
        - **NotImplementedError** - 设置了 block-cache/APC 调度参数。
        - **RuntimeError** - OPP 不可用、输入契约不满足、``conv_states`` 需要梯度，
          或算子拒绝描述符。

    支持平台：
        ``Ascend``
