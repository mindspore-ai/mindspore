# Copyright 2024 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Generator"""
from mindspore import context
from mindspore.ops.operations._inner_ops import Generator as GeneratorOp, GeneratorSetState
from mindspore.ops.primitive import constexpr
from mindspore._c_expression import (DeviceManagerConf, _create_generator, _get_default_generator,
                                     _manual_seed_all_generators)


_step_generator = GeneratorOp().set_device("CPU")
_set_state_generator = GeneratorSetState().set_device("CPU")


def _generator_device(device=None):
    """Resolve and validate the Generator device binding."""
    conf = DeviceManagerConf.get_instance()
    current_name = conf.get_device_target() if conf.is_device_enable() else context.get_context("device_target")
    current_index = conf.get_device_id() if conf.is_device_enable() else context.get_context("device_id")
    if device is None:
        return current_name, 0 if current_name == "CPU" else current_index
    if not isinstance(device, str):
        raise TypeError("Generator device must be a string or None.")
    parts = device.split(":")
    if len(parts) > 2 or parts[0] not in ("CPU", "GPU", "Ascend"):
        raise ValueError("Generator device must be CPU, GPU, or Ascend, optionally followed by :index.")
    name = parts[0]
    index = int(parts[1]) if len(parts) == 2 else (0 if name == "CPU" else current_index)
    if index < 0 or (name == "CPU" and index != 0):
        raise ValueError("Invalid Generator device index.")
    return name, index


@constexpr(reuse_result=False)
def _current_default_handle():
    # Resolve a resource identity for legacy Graph consumers; never consume state.
    name, index = _generator_device()
    return _get_default_generator(name, index)


def _check_seed(seed):  # pylint: disable=redefined-outer-name
    if not isinstance(seed, int):
        raise TypeError("Seed must be an integer.")
    if not -(1 << 63) <= seed < (1 << 64):
        raise ValueError("Seed must be in [-2**63, 2**64 - 1].")
    return seed & ((1 << 64) - 1)


def jit_class(cls):
    """Make class recognizable in graph mode"""
    setattr(cls, '__ms_class__', True)
    return cls


@jit_class
class Generator:
    """
    A device-bound generator that owns backend random state.
    Restoring its state replays the same sequence of supported random operations.

    .. note::
        Ascend random operators using Generator arguments support capturing generators
        in graph closures and Cell members, sharing their state with PyNative execution.
        These include multinomial, uniform, normal, rand, randn, randint, randperm,
        bernoulli and the corresponding in-place sampling operators.
        Dropout public functions and Cells do not expose a Generator argument;
        their internal calls use the execution device's default Generator.
        Legacy seed-based operators continue to use the compatibility step interface.
        State restoration also supports compiled graphs. Graph capture/replay and
        seed/query commands inside a compiled graph are not covered by this support.

    Args:
        device (str, optional): Device of this generator, for example ``"Ascend:0"``.
            ``None`` binds the generator to the current MindSpore device at construction.
            Default: ``None``.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore as ms
        >>> from mindspore import Generator
        >>> generator = Generator()
        >>> generator.manual_seed(5)
        >>> print(generator.initial_seed())
        5
        >>> state = generator.get_state()
        >>> generator.seed()
        >>> generator.set_state(state)
        >>> print(generator.initial_seed())
        5
    """

    def __init__(self, device=None):
        name, index = _generator_device(device)
        self._handle = _create_generator(name, index)

    @property
    def device(self):
        """The concrete device selected when this generator was created."""
        return f"{self._handle.device}:{self._handle.device_id}"

    def clone_state(self):
        """Return an independent generator with the same device and state."""
        result = object.__new__(Generator)
        result._handle = self._handle.clone()  # pylint: disable=protected-access
        return result

    def set_state(self, state):
        """Restore a state tensor produced by this backend's get_state()."""
        _set_state_generator(self._handle, state)

    def get_state(self):
        """Return an independent snapshot of the backend's random state."""
        return self._handle.get_state()

    def seed(self):
        """Set a random seed and return it."""
        return self._handle.seed()

    def manual_seed(self, seed):  # pylint: disable=redefined-outer-name
        """Set the seed, reset this generator's state and return this generator."""
        self._handle.manual_seed(_check_seed(seed))
        return self

    def initial_seed(self):
        """Return this generator's current seed."""
        return self._handle.initial_seed()

    def _step(self, step):
        """Compatibility entry for legacy seed/offset consumers."""
        return _step_generator(self._handle, step)


@jit_class
class _DefaultGenerator(Generator):
    """A view of the current device's registered default; owns no RNG state."""
    def __init__(self):  # pylint: disable=super-init-not-called
        # This view resolves the registered default and must not allocate a new handle.
        pass

    @property
    def _handle(self):
        return _current_default_handle()


default_generator = _DefaultGenerator()


def seed():  # pylint: disable=redefined-outer-name
    """
    Seed the default generator with a random number.

    Returns:
        int, the randomly generated seed.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import seed
        >>> print(seed())
        1663920602
    """
    return default_generator.seed()


def manual_seed(seed):  # pylint: disable=redefined-outer-name
    """
    Set the seed for existing and lazily created backend default generators.

    Args:
        seed (int): The seed value for the default generator.

    Returns:
        Generator, the current device's default generator.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import manual_seed, initial_seed
        >>> manual_seed(13)
        >>> print(initial_seed())
        13
    """
    _manual_seed_all_generators(_check_seed(seed))
    return default_generator


def initial_seed():
    """
    Return the initial seed of the default generator.

    Returns:
        int, the initial seed of the default generator.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import manual_seed, initial_seed
        >>> manual_seed(14)
        >>> print(initial_seed())
        14
    """
    return default_generator.initial_seed()


def get_rng_state():
    """
    Get the state of the current device's default generator.

    Returns:
        Tensor, the generator state.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import get_rng_state
        >>> state = get_rng_state()
    """
    return default_generator.get_state()


def set_rng_state(state):  # pylint: disable=redefined-outer-name
    """
    Set the state of the current device's default generator.

    Args:
        state (Tensor): The target state of the default generator.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import set_rng_state, get_rng_state
        >>> state = get_rng_state()
        >>> set_rng_state(state)
    """
    default_generator.set_state(state)


def _default_generator_for(device=None):
    """Return a Generator bound to the registered default instance of `device`."""
    name, index = _generator_device(device)
    view = object.__new__(Generator)
    view._handle = _get_default_generator(name, index)  # pylint: disable=protected-access
    return view


def get_cpu_rng_state():
    """
    Get the state of the CPU default generator.

    Returns:
        Tensor, the CPU generator state.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import get_cpu_rng_state
        >>> state = get_cpu_rng_state()
    """
    return _default_generator_for("CPU").get_state()


def set_cpu_rng_state(state):
    """
    Set the state of the CPU default generator.

    Args:
        state (Tensor): The target state of the CPU default generator.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import set_cpu_rng_state, get_cpu_rng_state
        >>> state = get_cpu_rng_state()
        >>> set_cpu_rng_state(state)
    """
    _default_generator_for("CPU").set_state(state)


def get_device_rng_state(device=None):
    """
    Get the state of the default generator bound to `device`.

    Args:
        device (str, optional): Device such as ``"Ascend:0"`` or ``"CPU"``.
            Default ``None`` uses the current device.

    Returns:
        Tensor, the generator state of that device.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import get_device_rng_state
        >>> state = get_device_rng_state("Ascend:0")
    """
    return _default_generator_for(device).get_state()


def set_device_rng_state(state, device=None):
    """
    Set the state of the default generator bound to `device`.

    Args:
        state (Tensor): The target state of that device's default generator.
        device (str, optional): Device such as ``"Ascend:0"`` or ``"CPU"``.
            Default ``None`` uses the current device.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import set_device_rng_state, get_device_rng_state
        >>> state = get_device_rng_state("Ascend:0")
        >>> set_device_rng_state(state, "Ascend:0")
    """
    _default_generator_for(device).set_state(state)


__all__ = [
    "Generator", "default_generator", "seed", "manual_seed", "initial_seed", "set_rng_state", "get_rng_state",
    "get_cpu_rng_state", "set_cpu_rng_state", "get_device_rng_state", "set_device_rng_state",
]
