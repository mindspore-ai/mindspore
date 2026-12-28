cann_ops_transformer.block_attention_residuals
=============================================

.. py:function:: cann_ops_transformer.block_attention_residuals(partial_block, block_res, proj_weight, norm_weight, valid_block_num=-1, norm_eps=1.0e-6)

    将 ``block_res`` 的前 ``N`` 行与 ``partial_block`` 作为第 ``N`` 行拼接，逐行做 RMS 归一化，
    用 ``norm_weight * proj_weight`` 投影打分，按行做 softmax 后与 **原始** 值加权融合，返回 ``hidden_states``。

    .. note::
        支持 Ascend PyNative 一阶自动求导。训练时保存原生前向的归一化系数和概率，
        并调用 ``block_attention_residuals_backward``。反向要求 ``T >= 64`` 且
        ``2048 <= H <= 500000``。关闭梯度时不保存辅助输出。不支持高阶梯度。

    .. note::
        需要导出 ``aclnnBlockAttentionResiduals`` 的兼容 CANN 组件
        （``libopapi_transformer.so``）及对应芯片的 OPP kernel；仅有 Python 包装 wheel
        不提供该内核。自定义 OPP 必须在启动 Python 前配置 ``ASCEND_CUSTOM_OPP_PATH``。
        共享 MSAdapter 桥接库随 MindSpore 预编译，首次调用时加载，不执行 JIT。

    参数：
        - **partial_block** (Tensor) - float16、bfloat16 或 float32，形状为 :math:`(T, H)`，
          作为拼接后的最后一行。
        - **block_res** (Tensor) - 与 ``partial_block`` 同 dtype，形状为 :math:`(T, N, H)`。
        - **proj_weight** (Tensor) - 与 ``partial_block`` 同 dtype，形状为 :math:`(H)` 或 :math:`(1, H)`。
        - **norm_weight** (Tensor) - 与 ``partial_block`` 同 dtype，形状为 :math:`(H)`。

    关键字参数：
        - **valid_block_num** (int，可选) - 预留属性，仅支持 ``-1``（表示使用 ``N``）或等于 ``N``。默认值： ``-1``。
        - **norm_eps** (float，可选) - RMS 归一化的正数值稳定项。默认值： ``1.0e-6``。

    返回：
        Tensor，形状为 :math:`(T, H)`，dtype 与 ``partial_block`` 一致。

    异常：
        - **TypeError** - 参数无法转换为所需原生类型。
        - **RuntimeError** - Tensor 未定义、dtype 或形状不符合约束、
          ``valid_block_num`` 或 ``norm_eps`` 越界，或原生算子不可用、原生调用失败。

    约束说明：
        ``T >= 0``、``H >= 1``、``N`` 取值范围为 1～100；四个输入的 dtype 与设备必须一致；
        数据格式为 ND。

    支持平台：
        ``Ascend``
