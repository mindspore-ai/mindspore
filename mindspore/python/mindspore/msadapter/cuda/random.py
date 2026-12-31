"""Access the default RNG state of an Ascend device."""

from typing import Optional, Union

import msadapter
from msadapter import Tensor
from msadapter._device import _device_target_and_index

import mindspore
from mindspore.common.generator import _default_generator_for


_Device = Optional[Union[int, str, msadapter.device]]


def _resolve_device(device: _Device):
    """Resolve an adapter device descriptor to a MindSpore device string."""
    target, index = _device_target_and_index("npu" if device is None else device)
    if target != "Ascend":
        raise ValueError(f"Expected a cuda or npu device, but got {device}")
    return f"Ascend:{index}"


def get_rng_state(device: _Device = "npu") -> Tensor:
    """Return the specified accelerator default generator state as a CPU byte tensor."""
    return mindspore.get_device_rng_state(_resolve_device(device))


def set_rng_state(state: Tensor, device: _Device = "npu") -> None:
    """Restore the specified accelerator default generator state."""
    mindspore.set_device_rng_state(state, _resolve_device(device))


def initial_seed(device: _Device = "npu") -> int:
    """Return the initial seed of the specified accelerator default generator."""
    return _default_generator_for(_resolve_device(device)).initial_seed()
