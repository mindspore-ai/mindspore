"""inner ops"""
import mindspore
from mindspore.device_manager import get_current_device
from mindspore import ops
from ..configs import use_pyboost

def cast(input, dtype):
    return ops.cast(input, dtype)

def assign(input, other):
    return ops.assign(input, other)

def pad(input, pad, mode='constant', value=0.0):  # pylint: disable=redefined-outer-name
    if use_pyboost():
        return mindspore.mint.nn.functional.pad(input, pad, mode, value)
    if mode == 'reflect':
        return ops.pad(input, pad, mode)
    return ops.pad(input, pad, mode, value)

def get_item(t):
    if isinstance(t, mindspore.Tensor):
        if t.numel() == 1:
            return t.item()
        raise ValueError("Cannot get item from tensor whose size is larger than 1")
    return t

def standardize_device(device=None):
    if device is None:
        return None
    from .._device import _device_target_and_index
    return _device_target_and_index(device)[0]

def _copy_out(out, value):
    """Copy value into out, resizing an empty out, and return the original out."""
    if out.shape != value.shape:
        if out.numel() != 0:
            raise RuntimeError(f"out shape {tuple(out.shape)} does not match result shape {tuple(value.shape)}")
        out.data = out.new_empty(value.shape)
    try:
        out.copy_(value)
    except ValueError as exc:
        # ENABLE_TEST builds route Tensor.copy_ to the Python stub tensor_copy_.
        if (get_current_device().device_target == 'GPU' or
                "should not come here for copy_ method" not in str(exc)):
            raise
        ops.assign(out, value)
    return out

def call_ms_func(func_name, *args, **kwargs):
    out = kwargs.pop('out', None)
    if out is None:
        return func_name(*args, **kwargs)
    if get_current_device().device_target == 'GPU':
        return out.copy_(func_name(*args, **kwargs))
    return _copy_out(out, func_name(*args, **kwargs))

__all__ = ['cast', 'assign']
