"""tensor op"""
from contextlib import contextmanager

import mindspore
from mindspore._c_expression import _as_tensor
from mindspore.mint import _foreach_copy_

from .._bind import get_default_dtype
from .._device import _device_target_and_index, _device_to_native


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
    """Map a factory target and keep an explicit NPU selection active during construction."""
    if value is None:
        yield _device_to_native(None, use_scope=use_scope)
        return

    target, index = _device_target_and_index(value)
    if target != "Ascend":
        yield target
        return

    from ..cuda import device as cuda_device

    # PyNative threads share device selection. Avoid concurrent device switches.
    with cuda_device(index):
        yield f"Ascend:{index}"


def as_tensor(data, *, dtype=None, device=None):
    """Reuse the input where possible and preserve the autograd graph on conversion."""
    with _factory_device(device) as target:
        return _as_tensor(data, dtype=dtype, device=target, default_dtype=get_default_dtype())

__all__ = ['as_tensor', 'is_tensor', 'is_floating_point', 'is_complex', 'numel', '_foreach_copy_']
