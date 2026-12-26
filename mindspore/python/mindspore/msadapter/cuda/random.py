"""Access the host RNG state used by the current Ascend device."""

from typing import Optional, Union

import msadapter
from msadapter import Tensor
from msadapter._device import _device_target_and_index


_Device = Optional[Union[int, str, msadapter.device]]


def _get_generator(device: _Device):
    """Resolve the default generator for the current Ascend device."""
    target, index = _device_target_and_index("npu" if device is None else device)
    if target != "Ascend":
        raise ValueError(f"Expected a cuda or npu device, but got {device}")
    if index != msadapter.cuda.current_device():
        raise RuntimeError(f"RNG state is only available for the current device, got {device}")
    return msadapter.cuda.default_generators[index]


def get_rng_state(device: _Device = "cuda") -> Tensor:
    """Return the current accelerator generator state as a CPU byte tensor."""
    return _get_generator(device).get_state()


def set_rng_state(state: Tensor, device: _Device = "cuda") -> None:
    """Restore the accelerator generator state, including inside a fork_rng scope."""
    _get_generator(device).set_state(state)
