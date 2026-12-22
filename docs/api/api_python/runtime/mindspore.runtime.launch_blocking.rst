mindspore.runtime.launch_blocking
=======================================

.. py:function:: mindspore.runtime.launch_blocking(enable=True)

    控制算子下发后是否等待设备执行完成。开启同步有助于根据调用栈定位出错的算子，可能降低执行性能。

    仅支持在 PyNative 模式下动态切换，暂不支持图模式（GRAPH_MODE）。

    此设置对整个进程生效。请在主线程调用，并确保切换期间没有其他线程提交算子。
    切换前会等待已提交的 PyNative 任务和设备流执行完成。如果同步失败，接口将抛出异常并保留原设置。

    初始值由环境变量 `MS_DEV_LAUNCH_BLOCKING` 决定。传入 ``False`` 可覆盖环境变量的初始值。
    仿真等级为 3 或设置了 ``pynative_synchronize=True`` 时仍会强制同步。
    此接口不改变 :func:`mindspore.runtime.host_blocking` 的设置。

    参数：
        - **enable** (bool，可选) - 传入 ``True`` 开启同步，传入 ``False`` 允许异步执行。默认值：``True``。

    异常：
        - **TypeError** - 如果 `enable` 不是 bool 类型。
