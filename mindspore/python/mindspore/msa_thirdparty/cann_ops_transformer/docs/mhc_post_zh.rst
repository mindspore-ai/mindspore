cann_ops_transformer.mhc_post
=============================

.. py:function:: cann_ops_transformer.mhc_post(x, h_res, h_out, h_post)

    执行 MHC（Manifold-Constrained Hyper-Connection）的 Post 映射，对上一层输出
    ``h_out`` 做 Post Mapping，对当前层输入 ``x`` 做 Res Mapping 后再叠加残差连接：

    .. math::

        x_{l+1}[i, :] = H_{t}^{post}[i] \cdot h_{l}^{out}[:]
                        + \sum_{j=0}^{n-1} H_{l}^{res}[j, i] \cdot x_{l}[j, :]

    .. note::
        仅支持 Ascend PyNative 裸前向，无 autograd 规则；上游反向接口
        ``mhc_post_backward`` 属于另一个公开接口，不在本次接入范围内。
        ``h_res`` 仅在 Ascend 950（提供方以 ``DAV_3510`` 判断）允许为 ``None``；
        Ascend A2/A3 必须传入 ``h_res``，为 ``None`` 会由原生算子拒绝而不是退化为直接残差连接。
        需要包含 ``MhcPost`` 的兼容 CANN ops-transformer 原生包，Python 包装 wheel
        不提供该内核。共享 MSAdapter 桥接库随 MindSpore 预编译，首次调用时加载，
        不执行 JIT；它不构成完整的 MindSpore wheel 构建。

    参数：
        - **x** (Tensor) - float16 或 bfloat16 的当前层输入，shape 为
          :math:`(T, n, D)` 或 :math:`(B, S, n, D)`；Ascend A2/A3 上 ``n`` 必须为 ``4``，
          ``D`` 必须满足 ``0 < D < 100000`` 且为 ``128`` 的整数倍。
        - **h_res** (Union[Tensor, None]) - float32 的残差连接矩阵，shape 为
          :math:`(T, n, n)` 或 :math:`(B, S, n, n)`；Ascend A2/A3 必选。
        - **h_out** (Tensor) - float16 或 bfloat16 的上一层输出，shape 为
          :math:`(T, D)` 或 :math:`(B, S, D)`，dtype 必须与 ``x`` 一致。
        - **h_post** (Tensor) - float32 的 Post 映射矩阵，shape 为
          :math:`(T, n)` 或 :math:`(B, S, n)`。

    返回：
        Tensor，dtype 和 shape 与 ``x`` 相同。

    异常：
        - **TypeError** - dtype 不在文档范围内，或主要输入 dtype 与 ``x`` 不一致。
        - **ValueError** - 秩或 shape 违反算子约束。
        - **RuntimeError** - 共享桥接库或已安装的 CANN 算子不可用，或原生算子拒绝芯片专属约束（如 A2/A3 的 ``h_res=None``）。

    支持平台：
        ``Ascend``
