mindspore.Tensor.add\_
======================

.. py:method:: mindspore.Tensor.add_(other, *, alpha=1) -> Tensor

    :func:`mindspore.Tensor.add` 的in-place版本。

    .. note::
        稀疏更新仅支持 CPU PyNative 上的稠密 self 和 COO other，并依赖 sparse bridge V1。
        两者形状必须完全相同；不支持广播，也不支持目标与稀疏分量存储重叠。
        更新保留 self 的存储并返回 self；不支持稀疏 self 或 CSR 更新。
        当前不支持稀疏自动微分。
