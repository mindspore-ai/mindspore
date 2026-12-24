"""tensor op"""
import mindspore
from mindspore.mint import _foreach_copy_

from .._device import _device_target_and_index

def _tensor_source_device(input):
    """Return the canonical target name of the device a tensor currently lives on."""
    if input.is_meta:
        return "meta"
    source = str(input.device).split(':', maxsplit=1)[0]
    return {"npu": "Ascend", "Ascend": "Ascend", "cpu": "CPU", "CPU": "CPU"}.get(source, source)

def create_tensor_on_device(data, dtype, device):
    """Create or move `data` to the target device.

    A Tensor input is not rebuilt blindly: its real device is checked first, so a meta tensor
    is never silently kept meta (or silently copied) when a real device is requested.
    """
    target = _device_target_and_index(device)[0]
    if isinstance(data, mindspore.Tensor):
        source = _tensor_source_device(data)
        if source == "meta" and target != "meta":
            raise RuntimeError(
                "Cannot copy tensor data from the meta device to a real device. Create an empty "
                "tensor on the target device (e.g. empty_like) and fill it explicitly.")
        if source == target:
            if source == "meta":
                # `to(dtype=...)` keeps the meta device; the copy constructor is not used for a
                # dtype change on a meta tensor.
                if dtype is None:
                    return mindspore.Tensor(data)
                return data.to(dtype=dtype)
            return mindspore.Tensor(data, dtype=dtype)
        return data.to(device=target, dtype=dtype)
    if target == "meta":
        return mindspore.Tensor(data, dtype=dtype, device="meta")
    if target != "Ascend" and target == mindspore.get_current_device().device_target:
        return mindspore.Tensor(data, dtype=dtype)
    if target == "CPU":
        return mindspore.Tensor(data, dtype=dtype, device="CPU")
    return mindspore.Tensor(data, dtype=dtype, device="CPU").to(target)

def is_tensor(input):
    return isinstance(input, mindspore.Tensor)

def is_floating_point(input):
    if is_tensor(input):
        return input.is_floating_point()

    raise TypeError(f"is_floating_point(): argument 'input' (position 1) must be Tensor, not '{type(input).__name__}')")

def is_complex(input):
    if is_tensor(input):
        return input.is_complex()

    raise TypeError(f"is_complex(): argument 'input' (position 1) must be Tensor, not '{type(input).__name__}')")

def numel(input):
    return input.numel()

def as_tensor(data, dtype=None, device=None, **kwarg):
    """Convert `data` to a tensor, optionally on the specified device."""
    if device is None:
        return mindspore.Tensor(data, dtype)
    return create_tensor_on_device(data, dtype, device)

__all__ = ['as_tensor', 'is_tensor', 'is_floating_point', 'is_complex', 'numel', '_foreach_copy_']
