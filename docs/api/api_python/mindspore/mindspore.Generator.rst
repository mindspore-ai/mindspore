mindspore.Generator
======================

.. py:class:: mindspore.Generator(device=None)

    管理随机数状态的生成器，为随机函数提供seed和offset。当seed和offset固定时，随机函数产生相同的随机序列。

    .. note::
        Ascend上已接入Generator参数的随机算子支持通过图函数闭包和Cell成员捕获Generator，
        并与PyNative共享状态。这些算子包括multinomial、uniform、normal、rand、randn、randint、
        randperm、bernoulli以及对应的原地采样算子。Dropout公开函数和Cell不暴露Generator参数，
        其内部调用使用执行设备的默认Generator；旧的seed型算子继续通过兼容接口推进状态。
        此支持不包含ACL Graph捕获重放及编译图内部的状态管理命令。

    参数：
        - **device** (str，可选) - 生成器绑定的设备，例如 ``"Ascend:0"``。支持 ``"CPU"``、
          ``"GPU"`` 和 ``"Ascend"``，可用 ``:index`` 指定设备编号。省略编号时，CPU使用0，其他后端使用当前设备编号。
          默认 ``None``，在构造时绑定当前设备；后续切换设备不会改变已有生成器的绑定。
          已迁移为Generator参数的算子会校验设备是否匹配。

    .. py:method:: clone_state()

        返回设备和当前随机状态相同、后续状态独立的生成器。

        返回：
            Generator，独立的生成器实例。

    .. py:method:: get_state()

        获取生成器状态。

        返回：
            Tensor，生成器的状态。

    .. py:method:: initial_seed()

        返回生成器的初始种子。

        返回：
            int，生成器的初始化种子。

    .. py:method:: manual_seed(seed)

        设置生成器种子。

        参数：
            - **seed** (int) - 生成器的种子。

        返回：
            生成器自身。

    .. py:method:: seed()

        生成可作为生成器种子的随机种子。

        返回：
            int，随机生成的种子。

    .. py:method:: set_state(state)

        设置生成器状态。

        参数：
            - **state** (Tensor) - 生成器的状态。
