mindspore.manual_seed
========================

.. py:function:: mindspore.manual_seed(seed)

    设置各后端默认生成器的种子。之后创建的默认生成器也使用此种子，独立创建的Generator不受影响。

    参数：
        - **seed** (int) - 默认生成器的种子。

    返回：
        Generator，当前设备的默认生成器。
