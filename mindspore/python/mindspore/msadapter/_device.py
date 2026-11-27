"""Translate adapter device descriptors to MindSpore device names."""

import mindspore


_DEVICE_TARGETS = {
    "cpu": "CPU",
    "cuda": "Ascend",
    "npu": "Ascend",
    "ascend": "Ascend",
    "meta": "meta",
}


def _device_target_and_index(value):
    from .types import device

    if not isinstance(value, device):
        if not isinstance(value, (str, int)) or isinstance(value, bool):
            raise TypeError("device must be a string, integer or msadapter.device")
        value = device(value)
    target = _DEVICE_TARGETS.get(value.type.lower())
    if target is None:
        raise ValueError(f"Unsupported device type: {value.type}")
    index = value.index
    if index is not None:
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("device index must be an integer")
        if index < 0:
            raise ValueError("device index must be non-negative")
    else:
        current = mindspore.get_current_device()
        index = current.device_id if current.device_target == target else 0
    return target, index
