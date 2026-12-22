mindspore.runtime.host_blocking
===============================

.. py:function:: mindspore.runtime.host_blocking(enable=True)

    控制Host侧运行时队列是否在提交任务的线程上直接执行任务。

    仅支持在 PyNative 模式下动态切换，暂不支持图模式（GRAPH_MODE）。

    此配置在进程内生效。请在主线程调用，并确保切换期间其他线程不会提交算子。
    更改配置前，MindSpore会等待已提交的PyNative任务和设备流执行完成。同步失败时会抛出异常并保留原配置。

    初始值由环境变量 ``MS_DEV_HOST_BLOCKING_RUN`` 决定。此接口不改变 :func:`mindspore.runtime.launch_blocking` 的设置。

    参数：
        - **enable** (bool，可选) - 设为 ``True`` 时在提交任务的线程上直接执行。设为 ``False`` 时允许支持异步执行的队列使用工作线程。默认值为 ``True``。

    异常：
        - **TypeError** - `enable` 的类型不是bool。
