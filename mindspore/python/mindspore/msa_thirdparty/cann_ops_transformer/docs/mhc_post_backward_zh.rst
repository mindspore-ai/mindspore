cann_ops_transformer.mhc_post_backward
=====================================

.. py:function:: cann_ops_transformer.mhc_post_backward(grad_output, x, h_res, h_out, h_post)

    MHC（Manifold-Constrained Hyper-Connection）Post 映射的反向算子。前向按
   ``h_post`` 混合上一层输出 ``h_out``，按 ``h_res`` 混合 ``x`` 的各连接通道，
   再进行残差连接；本算子输出 ``x``、``h_res``、``h_out``、``h_post`` 的梯度：

   - ``grad_x = h_res @ grad_output``
   - ``grad_h_res = x @ grad_output^T``
   - ``grad_h_out = (grad_output * h_post.unsqueeze(-1)).sum(-2)``
   - ``grad_h_post = (grad_output * h_out.unsqueeze(-2)).sum(-1)``

   .. note::
        仅支持 Ascend PyNative 裸反向，无 autograd 规则；本次接入不含图模式
        和高阶梯度。原生算子随 CANN ``ops-transformer`` 包提供；仅有 Python 包装
        wheel 不提供该内核。共享 MSAdapter 桥接库随 MindSpore 预编译，首次调用时
        加载，不执行 JIT。
        ``h_res`` 仅在 Ascend 950 上可缺省（原生层按 ``DAV_3510`` 判定）；Ascend
        A2/A3 必须传入 ``h_res``。适配层不预先拦截缺省值，而是原样下传，由原生
        算子按芯片返回其自身错误（A2/A3 报 ``hRes must not be nullptr``），
        不退化为 ``grad_x = grad_output``，同时保持 Ascend 950 的契约可达。

    参数：
        - **grad_output** (Tensor) - 混合输出的梯度，float16 或 bfloat16，
          形状为 :math:`(T, n, D)` 或 :math:`(B, S, n, D)`，dtype 与 ``x`` 一致。
        - **x** (Tensor) - 前向输入，float16 或 bfloat16，形状同上。Ascend A2/A3
          上原生算子要求 ``n == 4`` 且 ``D`` 对齐到 ``128``（并在 ``[1, 100000]``
          内）；Ascend 950 还接受 ``n ∈ {4, 6, 8}``。这些随芯片变化的约束由原生
          算子负责校验，适配层不提前拦截。
        - **h_res** (Tensor) - 可选，仅 float32，残差连接矩阵，形状为
          :math:`(T, n, n)` 或 :math:`(B, S, n, n)`。传 ``None`` 或零元素 float32
          Tensor 表示无残差矩阵，仅 Ascend 950 接受；Ascend A2/A3 由原生算子拒绝。
        - **h_out** (Tensor) - 上一层输出，float16 或 bfloat16，dtype 与 ``x``
          一致，形状为 :math:`(T, D)` 或 :math:`(B, S, D)`。
        - **h_post** (Tensor) - 仅 float32，Post 映射矩阵，形状为
          :math:`(T, n)` 或 :math:`(B, S, n)`。

    返回：
        tuple[Tensor]，依次为 ``x``、``h_res``、``h_out`` 和 ``h_post`` 的梯度：
        ``grad_x`` 随 ``x`` 的 dtype 和形状，``grad_h_res`` 为 float32 且形状为
        :math:`(T, n, n)` 或 :math:`(B, S, n, n)`，``grad_h_out`` 随 ``h_out``，
        ``grad_h_post`` 为 float32 且随 ``h_post``。

    异常：
        - **TypeError** - dtype 不在支持集合内，或主输入 dtype 与 ``x`` 不一致。
        - **ValueError** - 秩或输入之间的形状关系不符合算子契约。
        - **RuntimeError** - 共享桥接库或已安装的 CANN 算子不可用，或原生算子
          拒绝输入（包括 Ascend A2/A3 上的缺省 ``h_res``、``n != 4`` 或 ``D``
          未对齐到 ``128`` 等随芯片变化的约束）。

    支持平台：
        ``Ascend``
