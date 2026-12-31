torch.ops.custom.npu_aggregate_hidden
=====================================

.. py:function:: torch.ops.custom.npu_aggregate_hidden(input, weight, *, mask=None)

    沿序列对每个隐藏通道独立进行窗口为 3 的因果卷积。序列开头补两个零。
    掩码为假时对应位置的输出为零，省略掩码时保留所有输出。

    .. math::

        y_{s,b,h} = m_{b,s} \sum_{k=0}^2 x_{s+k-2,b,h} w_{k,h}.

    .. note::
        在 Ascend A2、A3 上使用时，须加载含 ``aclnnAiInfraAggregateHidden`` 的 Omni Ops 训练算子包。
        PyNative 模式下通过 ``torch.ops.custom.npu_aggregate_hidden_grad`` 计算输入和权重的一阶梯度。

    参数：
        - **input** (Tensor) - 形状为 :math:`(S, B, H)` 的隐藏状态，数据类型为 float16 或 bfloat16。
          S、B、H 的取值范围分别为 [1, 32768]、[1, 8]、[384, 24576]。
        - **weight** (Tensor) - 形状为 :math:`(3, H)` 的卷积权重，数据类型与 ``input`` 一致。
          最后一行权重作用于当前词元。

    关键字参数：
        - **mask** (Union[Tensor, None]，可选) - 形状为 :math:`(B, S)` 的布尔输出掩码。
          默认为 ``None``。

    返回：
        Tensor，形状和数据类型与 ``input`` 一致。

    异常：
        - **TypeError** - 将 ``mask`` 作为位置参数传入。
        - **ImportError** - MindSpore 安装包缺少 Ascend 三方扩展。
        - **RuntimeError** - Omni 算子不可用，或形状、数据类型不满足算子要求。

    支持平台：
        ``Ascend``

    样例：

    .. code-block:: python

        import mindspore as ms
        from mindspore import msadapter as torch
        import omni_training_custom_ops

        ms.set_context(mode=ms.PYNATIVE_MODE)
        ms.set_device("Ascend", 0)
        x = torch.ones((32, 2, 384), dtype=torch.float16, device="npu")
        w = torch.ones((3, 384), dtype=x.dtype, device="npu")
        y = torch.ops.custom.npu_aggregate_hidden(x, w)
        print(tuple(y.shape))
        # (32, 2, 384)

    .. versionadded:: 3.0.0beta
