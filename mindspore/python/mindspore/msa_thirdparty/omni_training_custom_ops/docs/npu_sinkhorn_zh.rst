torch.ops.custom.npu_sinkhorn
=============================

.. py:function:: torch.ops.custom.npu_sinkhorn(x, *, out_flag=0, eps=1e-6, num_iters=20)

    在 Ascend PyNative 模式下对 mHC 混合矩阵执行 Sinkhorn 迭代归一化。
    需要匹配设备的 Omni 训练 OPP。导入 ``omni_training_custom_ops`` 完成注册。

    参数：
        - **x** (Tensor) - 非空 float32 输入，形状为 ``(T, N, N)`` 或 ``(B, S, N, N)``，N 支持 4、6、8。

    关键字参数：
        - **out_flag** (int，可选) - 设为 1 时保存反向所需的中间结果。默认值为 ``0``。
        - **eps** (float，可选) - 正的归一化稳定项。默认值为 ``1e-6``。
        - **num_iters** (int，可选) - 迭代次数，取值范围为 1 到 100。默认值为 ``20``。

    返回：
        三个 float32 Tensor 组成的元组。第一个与输入同形。设 P 为输入最后两维之前的形状，
        当 ``out_flag=1`` 时，后两项的形状分别为 ``(2*num_iters, N, N, *P)`` 和
        ``(2*num_iters, N, *P)``，供显式反向接口 ``npu_sinkhorn_grad`` 使用。
        当 ``out_flag=0`` 时，后两项形状均为 ``(0,)``。

    异常：
        - **RuntimeError** - 设备输入为空、矩阵非方阵或设备拒绝参数时抛出。out_flag 仅可为 0 或 1。

    支持平台：
        ``Ascend``

    样例：

    .. code-block:: python

        import msadapter as torch
        import omni_training_custom_ops
        x = torch.randn(1024, 4, 4, dtype=torch.float32, device="npu")
        y, norm, sums = torch.ops.custom.npu_sinkhorn(x, out_flag=1)
        print(tuple(norm.shape))  # (40, 4, 4, 1024)

    .. versionadded:: 3.0.0beta
