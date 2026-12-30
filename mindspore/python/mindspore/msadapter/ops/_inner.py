"""inner ops"""
import mindspore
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

def _copy_out(out, value):
    if out.shape != value.shape:
        if out.numel() != 0:
            raise RuntimeError(f"out shape {tuple(out.shape)} does not match result shape {tuple(value.shape)}")
        out.data = out.new_empty(value.shape)
    out.copy_(value)
    return out

def call_ms_func(func_name, *args, **kwargs):
    out = kwargs.pop('out', None)
    if out is None:
        return func_name(*args, **kwargs)
    tmp = func_name(*args, **kwargs)
    return out.copy_(tmp)

__all__ = ['cast', 'assign']
