"""Translate between adapter device descriptors and MindSpore device names."""

import mindspore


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


def _parse_device(value):
    """Validate the descriptor without resolving an omitted index."""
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


def _resolve_device_index(target, index):
    """Resolve an omitted index only when a concrete device is needed."""
    if index is not None:
        return index
    current = mindspore.get_current_device()
    return current.device_id if current.device_target == target else 0


def _device_target_and_index(value):
    """Resolve the target and index used by a device context."""
    target, index = _parse_device(value)
    return target, _resolve_device_index(target, index)


def _native_device_name(target, index):
    """Preserve the requested Ascend index for native device diagnostics."""
    if target == "Ascend" and index is not None:
        return f"{target}:{index}"
    return target


def _device_to_native(value):
    """Translate an explicit device without applying factory defaults."""
    if value is None:
        return None
    return _native_device_name(*_parse_device(value))
