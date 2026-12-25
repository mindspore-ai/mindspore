"""Translate between adapter device descriptors and MindSpore device names."""

import mindspore
from mindspore.common.device import _get_scoped_device


_DEVICE_TARGETS = {
    "cpu": "CPU",
    "cuda": "Ascend",
    "npu": "Ascend",
    "ascend": "Ascend",
    "meta": "meta",
}


def _device_from_native(value):
    """Translate a native device name without dropping an explicit index."""
    from .types import device

    result = device(value)
    if result.type == "Ascend":
        result.type = "npu"
    elif result.type == "CPU":
        result.type = "cpu"
    return result


def _device_spec(value):
    """Validate the device type and any supplied index."""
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
    return target, index


def _device_target_and_index(value):
    """Resolve the index used by a device context."""
    target, index = _device_spec(value)
    if index is None:
        current = mindspore.get_current_device()
        index = current.device_id if current.device_target == target else 0
    return target, index


def _device_to_native(value, *, use_scope=False):
    """Translate an explicit device or use the active device scope for a factory."""
    if value is None:
        scoped_device = _get_scoped_device() if use_scope else None
        if scoped_device is None:
            return None
        target, index = scoped_device.device_target, scoped_device.device_id
    else:
        target, index = _device_spec(value)
    if target == "Ascend" and index is not None:
        return f"{target}:{index}"
    return target
