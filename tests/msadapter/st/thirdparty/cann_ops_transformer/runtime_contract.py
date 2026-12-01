"""Installed ops-transformer ABI and real DUT chip for the test bindings."""
import os


def is_a5():
    """Query the current DUT; no global device or per-machine path assumptions."""
    import mindspore as ms
    return ms.hal.get_device_name(int(os.environ.get("DEVICE_ID", "0")), "Ascend").startswith("Ascend950")
