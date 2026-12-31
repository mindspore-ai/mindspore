torch.ops.custom.npu_sinkhorn_grad
==================================

.. py:function:: torch.ops.custom.npu_sinkhorn_grad(grad_output, norm_out, sum_out)

    在 Ascend PyNative 模式下计算 mHC Sinkhorn 归一化的输入梯度。
    需要匹配设备的 Omni 训练 OPP。导入 ``omni_training_custom_ops`` 完成注册。
    两个缓存须来自同一次 ``out_flag=1`` 的前向计算。

    参数：
        - **grad_output** (Tensor) - float32 上游梯度，形状为 ``(*P, N, N)``，P 为 ``(T,)`` 或 ``(B, S)``。
        - **norm_out** (Tensor) - float32 归一化结果，形状为 ``(2*num_iters, N, N, *P)``，迭代次数为 1 到 100。
        - **sum_out** (Tensor) - float32 归一化求和结果，形状为 ``(2*num_iters, N, *P)``。

    返回：
        Tensor，形状和数据类型与 `grad_output` 相同的输入梯度。

    异常：
        - **RuntimeError** - 设备拒绝不匹配的缓存维度时抛出。

    支持平台：
        ``Ascend``

    样例：

    .. code-block:: python

        import msadapter as torch
        import omni_training_custom_ops
        dy = torch.randn(1024, 4, 4, device="npu", dtype=torch.float32)
        norm = torch.full((40, 4, 4, 1024), 0.25, device="npu", dtype=torch.float32)
        sums = torch.ones((40, 4, 1024), device="npu", dtype=torch.float32)
        dx = torch.ops.custom.npu_sinkhorn_grad(dy, norm, sums)
        print(tuple(dx.shape))  # (1024, 4, 4)

    .. versionadded:: 3.0.0beta
