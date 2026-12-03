cann_ops_transformer.block_attention_residuals_backward
======================================================

.. py:function:: cann_ops_transformer.block_attention_residuals_backward(partial_block, block_res, proj_weight, norm_weight, grad_hidden_states, inv_norm, probs, *, valid_block_num=-1)

    注意力残差（BlockAttentionResiduals）反向算子，融合 softmax 反向、
    RMS 归一化反向和注意力加权求和反向，输出前向保存的四个梯度。
    计算公式以前向保存的 ``inv_norm`` 和 ``probs`` 为准，不根据
    ``valid_block_num`` 重新构造掩码。

    .. note::
        已安装的 CANN 原生 provider（libopapi_transformer）要求 ``T >= 64``、``H`` 在
        ``[2048, 500000]`` 内，且 ``inv_norm``/``probs`` 在任意主输入 dtype 下都必须为
        float32；这三项在调用原生算子前即在本接口内校验，且要求所有输入位于同一设备。
        上述 T/H 边界严格于 README 与冻结 op_host 源码（二者取 0 下界），属于已安装产物的
        实际行为。
        仅支持 Ascend PyNative 裸反向计算，无 autograd 规则；本次接入不含图模式
        和高阶梯度。原生算子随 CANN ``ops-transformer`` 包提供；仅有 Python 包装
        wheel 不提供该内核。共享 MSAdapter 桥接库随 MindSpore 预编译，首次调用时
        加载，不执行 JIT。

    参数：
        - **partial_block** (Tensor) - 前向输入前缀和，float16、bfloat16 或 float32，
          形状为 :math:`(T, H)`；``T`` 必须不小于 64，``H`` 必须在 ``[2048, 500000]`` 内。
        - **block_res** (Tensor) - 前向输入分块残差，dtype 与 ``partial_block`` 一致，
          形状为 :math:`(T, N, H)`，``N`` 在 ``[0, 128]`` 内。
        - **proj_weight** (Tensor) - 前向投影权重，dtype 一致，形状为 :math:`(1, H)`。
        - **norm_weight** (Tensor) - 前向归一化权重，dtype 一致，形状为 :math:`(H,)`。
        - **grad_hidden_states** (Tensor) - 前向输出的上游梯度，dtype 一致，
          形状为 :math:`(T, H)`。
        - **inv_norm** (Tensor) - 前向保存的逐行归一化系数，仅 float32，
          形状为 :math:`(T, N+1)`。
        - **probs** (Tensor) - 前向 softmax 概率，仅 float32，形状为 :math:`(T, N+1)`。

    关键字参数：
        - **valid_block_num** (int，可选) - 预留属性，当前不参与计算；
          仅接受 ``-1`` 或 ``block_res.shape[1]``。默认值： ``-1``。

    返回：
        tuple[Tensor]，依次为 ``partial_block``、``block_res``、``proj_weight``
        和 ``norm_weight`` 的梯度，形状和 dtype 分别与对应输入一致：
        :math:`(T, H)`、:math:`(T, N, H)`、:math:`(1, H)`、:math:`(H,)`。

    异常：
        - **TypeError** - dtype 不在支持集合内，或主输入 dtype 与 ``partial_block`` 不一致。
        - **ValueError** - 秩、形状或 ``valid_block_num`` 取值不符合算子约束。
        - **RuntimeError** - 共享桥接库或已安装的 CANN 算子不可用，或原生算子拒绝输入。

    支持平台：
        ``Ascend``
