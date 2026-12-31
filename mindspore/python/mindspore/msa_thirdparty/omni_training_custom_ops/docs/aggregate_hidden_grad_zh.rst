torch.ops.custom.npu_aggregate_hidden_grad
==========================================

.. py:function:: torch.ops.custom.npu_aggregate_hidden_grad(grad_output, input, weight, *, mask=None)

    计算窗口为 3 的逐通道因果卷积对输入和滤波权重的一阶梯度。
    令 :math:`g_{s,b}` 为掩码处理后的输出梯度。序列范围外的梯度按零处理，各通道独立计算。

    .. math::

        dx_{s,b} = \sum_{k=0}^2 g_{s+2-k,b} w_k,\qquad
        dw_k = \sum_{s,b} g_{s+2-k,b} x_{s,b}.

    .. note::
        在 Ascend A2、A3 的 PyNative 模式下使用。
        运行前须加载含 ``aclnnAiInfraAggregateHiddenGrad`` 的 Omni Ops 训练算子包。

    参数：
        - **grad_output** (Tensor) - 输出梯度，形状和数据类型与 ``input`` 一致。
        - **input** (Tensor) - 形状为 :math:`(S, B, H)` 的隐藏状态，数据类型为 float16 或 bfloat16。
          S、B、H 的取值范围分别为 [1, 32768]、[1, 8]、[384, 24576]。
        - **weight** (Tensor) - 形状为 :math:`(3, H)` 的卷积权重，数据类型与 ``input`` 一致。

    关键字参数：
        - **mask** (Union[Tensor, None]，可选) - 形状为 :math:`(B, S)` 的布尔张量。
          值为 ``False`` 的位置不传递输出梯度。默认为 ``None``，表示不使用掩码。

    返回：
        包含两个 Tensor 的元组。第一项为输入梯度，第二项为权重梯度。
        两项的形状和数据类型分别与 ``input``、``weight`` 一致。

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
        dx, dw = torch.ops.custom.npu_aggregate_hidden_grad(torch.ones_like(x), x, w)
        print(tuple(dx.shape), tuple(dw.shape))
        # (32, 2, 384) (3, 384)

    .. versionadded:: 3.0.0beta
