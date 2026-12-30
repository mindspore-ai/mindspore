"""tensor op"""
from contextlib import contextmanager

import mindspore
from mindspore._c_expression import _as_tensor
from mindspore.common.device import _get_scoped_device
from mindspore.mint import _foreach_copy_

from .._bind import get_default_dtype
from .._device import _native_device_name, _parse_device, _resolve_device_index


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


@contextmanager
def _factory_device(value, *, use_scope=True):
    """Inherit the active scope for tensor and as_tensor. new_tensor defaults to its receiver."""
    if value is None:
        scope = _get_scoped_device() if use_scope else None
        yield _native_device_name(*scope) if scope is not None else None
        return

    target, index = _parse_device(value)
    if target != "Ascend":
        yield target
        return

    from ..cuda import device as cuda_device

    # The first allocation uses the active context. The native argument keeps the requested index for diagnostics.
    index = _resolve_device_index(target, index)
    with cuda_device(index):
        yield _native_device_name(target, index)


def as_tensor(data, *, dtype=None, device=None):
    """Reuse the input where possible and preserve the autograd graph on conversion."""
    with _factory_device(device) as target:
        return _as_tensor(data, dtype=dtype, device=target, default_dtype=get_default_dtype())

__all__ = ['as_tensor', 'is_tensor', 'is_floating_point', 'is_complex', 'numel', '_foreach_copy_']
