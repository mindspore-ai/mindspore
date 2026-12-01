cann_ops_nn.situ_glu
====================

.. py:function:: cann_ops_nn.situ_glu(x, *, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True)

    沿指定轴将输入等分为 gate 和 up，计算 SiTU 门控线性单元。
    ``activate_left=True`` 时左半为 gate，否则右半为 gate。
    输出为 ``beta * tanh(gate / beta) * sigmoid(gate) * up``。
    当 ``linear_beta > 0`` 时，先令 ``up = linear_beta * tanh(up / linear_beta)``。

    .. note::
        仅支持 Ascend PyNative 裸前向，无 autograd 规则。上游反向接口
        ``situ_glu_grad``、图模式不在本次接入范围内。
        需要包含 ``aclnnSituGlu`` 的兼容 CANN ops-nn 原生包；Python 包装 wheel
        不提供该内核。自定义 OPP 必须在启动 Python 前配置 ``ASCEND_CUSTOM_OPP_PATH``。
        共享 MSAdapter 桥接库随 MindSpore 预编译，首次调用时加载，不执行 JIT。

    参数：
        - **x** (Tensor) - float16、bfloat16 或 float32 输入，秩为 1～8，
          指定轴的长度必须为偶数。支持非连续输入。

    关键字参数：
        - **dim** (int，可选) - 切分轴，范围为 ``[-x.ndim, x.ndim)``。默认值： ``-1``。
        - **beta** (float，可选) - SiTU 缩放参数，建议非零。默认值： ``1.0``。
        - **linear_beta** (float，可选) - up 分支变换的缩放参数，仅在正值时启用。默认值： ``0.0``。
        - **activate_left** (bool，可选) - 是否激活左半输入。默认值： ``True``。

    返回：
        Tensor，dtype 和秩与输入相同，仅 ``dim`` 轴长度减半。

    异常：
        - **TypeError** - 参数无法转换为所需原生类型。
        - **RuntimeError** - 输入 Tensor 未定义、秩、轴或切分长度非法，
          或原生算子不可用、原生调用失败。

    支持平台：
        ``Ascend``
