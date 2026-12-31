torch.ops.custom.npu_ai_infra_manifold_constrained_hyper_connection_post
========================================================================

.. py:function:: torch.ops.custom.npu_ai_infra_manifold_constrained_hyper_connection_post(x, h_res, h_out, h_post)

    将流形约束超连接（mHC）的残差流与注意力层或前馈层的输出组合，得到下一层的输入。对每个 token 执行以下计算。

    .. math::

        Y_{i,d} = \sum_j H^{res}_{j,i} X_{j,d} + H^{post}_i H^{out}_d

    .. note::
        导入 ``omni_training_custom_ops`` 后，可通过 ``torch.ops.custom`` 调用该算子。
        在 Ascend PyNative 模式下，需要安装与 A2 或 A3 匹配的 Omni Ops 训练算子包（OPP）。
        token 数 :math:`T` 或 :math:`B S` 的范围为 1 至 2097152，
        :math:`n` 取 4、6 或 8，且 :math:`384 \le D \le 24576`。
        该入口仅执行前向计算，梯度通过独立的显式接口计算。

    参数：
        - **x** (Tensor) - float16 或 bfloat16 的残差流，shape 为 :math:`(T, n, D)` 或 :math:`(B, S, n, D)`。
        - **h_res** (Tensor) - float32 的双随机矩阵，shape 为 :math:`(T, n, n)` 或 :math:`(B, S, n, n)`。
        - **h_out** (Tensor) - 网络层的输出，dtype 与 ``x`` 一致，shape 为 :math:`(T, D)` 或 :math:`(B, S, D)`。
        - **h_post** (Tensor) - float32 的 Post 映射权重，shape 为 :math:`(T, n)` 或 :math:`(B, S, n)`。

    返回：
        Tensor，下一层的输入，shape 和 dtype 与 ``x`` 一致。

    异常：
        - **TypeError** - 缺少必选 Tensor 或将其设为 ``None``。
        - **ImportError** - MindSpore 第三方算子扩展不可用。
        - **RuntimeError** - 原生算子不可用或拒绝输入。

    支持平台：
        ``Ascend``

    示例：

    .. code-block:: python

        import mindspore as ms
        import msadapter as torch
        import omni_training_custom_ops

        ms.set_context(mode=ms.PYNATIVE_MODE)
        ms.set_device("Ascend", 0)
        x = torch.ones((2, 4, 384), dtype=torch.float16, device="npu")
        h_res = torch.full((2, 4, 4), 0.25, dtype=torch.float32, device="npu")
        h_out = torch.ones((2, 384), dtype=torch.float16, device="npu")
        h_post = torch.ones((2, 4), dtype=torch.float32, device="npu")
        y = torch.ops.custom.npu_ai_infra_manifold_constrained_hyper_connection_post(x, h_res, h_out, h_post)
        print(tuple(y.shape))  # (2, 4, 384)

    .. versionadded:: 3.0.0beta
