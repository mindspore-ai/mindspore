"""CUDA-compatible device and stream entry points backed by MindSpore."""
from functools import lru_cache
from typing import Any, Tuple, Union
import os
import msadapter
from msadapter.types import Device
from msadapter._device import _device_target_and_index

import mindspore
from mindspore import Tensor, _c_expression
from mindspore import default_generator, manual_seed
from mindspore.common.generator import _default_generator_for as _mindspore_default_generator_for
from mindspore.runtime import (
    launch_blocking, dispatch_threads_num, set_cpu_affinity, set_kernel_launch_group,
    set_kernel_launch_capture, Stream, communication_stream, set_cur_stream,
    current_stream as _runtime_current_stream,
    default_stream, set_memory, empty_cache,
    memory_replay, reset_max_memory_reserved,
    Event, PluggableAllocator, MemPool, use_mem_pool,
    get_device_limit, set_device_limit, get_stream_limit, set_stream_limit, reset_stream_limit,
    StreamLimitCtx,
)
from mindspore.runtime import StreamCtx as stream

from . import memory, config, tunable, random
from .random import get_rng_state, initial_seed, set_rng_state
from .memory import (
    ctypes, CUDAPluggableAllocator, max_memory_reserved, memory_allocated,
    memory_reserved, memory_summary, reset_max_memory_allocated,
)
from .amp import *
from .config import set_option
from ..configs import support_bf16 as is_bf16_supported
from .typed_tensor import *
from ._matmul import matmul

StreamCtx = stream


def _npu_stream_handle(self):
    """Return the native handle of this Ascend stream, even after a context switch."""
    if self.device_name != "Ascend":
        raise AttributeError("npu_stream is only available on Ascend streams")
    handle = int(self.stream_ptr())
    if handle == 0:
        raise RuntimeError("Cannot get npu_stream: native Ascend stream lookup returned a null handle")
    return handle


# The adapter reuses the runtime Stream type for both new and current streams.
if not hasattr(Stream, "npu_stream"):
    Stream.npu_stream = property(_npu_stream_handle)


class StreamContext(stream):
    """Select a native stream and restore it on exit; ``None`` is a no-op.

    This uses the same current-device stream semantics as ``cuda.stream``.
    """

    def __init__(self, stream):  # pylint: disable=redefined-outer-name
        self._is_noop = stream is None
        if not self._is_noop:
            super().__init__(stream)

    def __enter__(self):
        if self._is_noop:
            return None
        return super().__enter__()

    def __exit__(self, exc_type, exc_value, traceback):
        if self._is_noop:
            return False
        return super().__exit__(exc_type, exc_value, traceback)


class graph:
    """Compatibility name for CUDA graph annotations, not a capture implementation.

    Importing this type does not enable CUDA graph capture. Constructing it
    fails explicitly rather than executing a capture region eagerly.
    """

    # Keep the public CUDA graph keyword compatible with callers.
    # pylint: disable=redefined-outer-name
    def __init__(self, cuda_graph, pool=None, stream=None, capture_error_mode="global"):
        raise NotImplementedError("MSAdapter does not support CUDA graph capture.")


class DefaultGenerators:
    def __getitem__(self, idx):
        if idx is None:
            return default_generator
        return _mindspore_default_generator_for(f"Ascend:{int(idx)}")

default_generators = DefaultGenerators()

def init():
    pass

def manual_seed_all(seed: int):
    manual_seed(seed)

def current_device():
    """Return the current MindSpore PyNative device ID as an integer."""
    return mindspore.get_current_device().device_id

def is_available():
    return True

def stress_detect(detect_type='aic'):
    """Run the Ascend stress detection test through MindSpore tools."""
    from mindspore.tools import stress_detect as _stress_detect  # pylint: disable=import-outside-toplevel

    return _stress_detect(detect_type)

def device_count():
    return mindspore.device_context.ascend.device_count()

def get_device_capability():
    return (8, 8)

device_map = {
    'cuda': 'Ascend',
    'npu': 'Ascend',
    'cpu': 'CPU'
}

# Keep keyword names compatible with callers despite the same-named exports.
def set_device(device):  # pylint: disable=redefined-outer-name
    """Select the native device corresponding to an Adapter device descriptor."""
    if os.getenv("USE_RAY", 'False').strip().lower() == 'true':
        if hasattr(device, "index"):
            mindspore.set_device("Ascend", device_id = device.index)
        else:
            mindspore.set_device("Ascend", device_id=device)

    def get_ms_device_type(device_type):
        ms_device_type = device_map.get(device_type, None)
        if ms_device_type is None:
            raise ValueError(f"Unsupported device type {device_type}, only 'cuda', 'npu' and 'cpu' is supported.")
        return ms_device_type

    if isinstance(device, str):
        splited_device = device.split(":")
        device_type = splited_device[0]
        device_id = int(splited_device[1]) if len(splited_device) > 1 else 0
        ms_device_type = get_ms_device_type(device_type)
        mindspore.set_device(device_target=ms_device_type, device_id=device_id)

    if not isinstance(device, str) and hasattr(device, "index") and device.index is not None:
        device_type = device.type if hasattr(device, "type") else None
        ms_device_type = get_ms_device_type(device_type)
        mindspore.set_device(device_target=ms_device_type, device_id=device.index)

def _get_device_target_and_id(device: Any, allow_cpu: bool = False) -> Tuple[str, int]:  # pylint: disable=redefined-outer-name
    r"""Get the device target and id from :attr:`device`, which can be a msadapter.device object, a Python integer,
    or ``None``.
    """
    if device is None:
        return None, mindspore.context.get_context('device_id')

    if isinstance(device, int):
        return None, device

    if isinstance(device, str):
        device = msadapter.device(device)

    if not isinstance(device, msadapter.device):
        raise TypeError(f"Argument 'device' must be int, str or msadapter.device, not {type(device).__name__}")

    ms_device_type = device.type
    if ms_device_type not in device_map.values():
        ms_device_type = device_map.get(device.type, None)

    if allow_cpu:
        if ms_device_type not in ['Ascend', 'CPU']:
            raise ValueError(f"Expected a cuda, npu or cpu device, but got {device.type}")
    elif ms_device_type != 'Ascend':
        raise ValueError(f"Expected a cuda or npu device, but got {device.type}")

    if device.index is None:
        if mindspore.context.get_context('device_target') == ms_device_type:
            device.index = mindspore.context.get_context('device_id')
        else:
            device.index = 0

    return ms_device_type, device.index

def current_stream(device: Union[Device, str, int, None] = None):  # pylint: disable=redefined-outer-name
    """Return the currently selected stream for the requested device.

    MSAdapter tracks one current stream per process on the active Ascend device.
    A device that resolves to a different index is rejected instead of silently
    returning another card's stream.
    """
    if device is not None:
        _, device_id = _get_device_target_and_id(device)
        current_id = mindspore.context.get_context('device_id')
        if device_id != current_id:
            raise ValueError(
                f"Requested device index {device_id} does not match the current device {current_id}.")
    return _runtime_current_stream()

@lru_cache(maxsize=1)
def _capture_query():
    """Resolve the optional AscendCL query lazily, without loading CANN on CPU."""
    try:
        query = ctypes.CDLL("libascendcl.so").aclmdlRICaptureGetInfo
    except AttributeError:
        return None
    query.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p))
    query.restype = ctypes.c_int
    return query


def is_current_stream_capturing():
    """Return whether the current Ascend stream is actively capturing a graph."""
    if mindspore.get_current_device().device_target != "Ascend" or not mindspore.hal.is_initialized("Ascend"):
        return False
    query = _capture_query()
    if query is None:
        return False
    status = ctypes.c_int()
    model = ctypes.c_void_p()
    ret = query(current_stream().npu_stream, ctypes.pointer(status), ctypes.pointer(model))
    if ret != 0:
        raise RuntimeError(f"aclmdlRICaptureGetInfo failed with error {ret}")
    return status.value == 1  # ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE


if hasattr(_c_expression, 'AscendDeviceProperties'):
    _c_expression.AscendDeviceProperties.multi_processor_count = 1

def get_device_properties(device: Union[Device, str, int] = None) -> Any:  # pylint: disable=redefined-outer-name
    device_target, device_id = _get_device_target_and_id(device)
    return mindspore.hal.get_device_properties(device_id, device_target)

def _lazy_call(callable, **kwargs):
    callable()

class device:
    r"""Temporarily select an Ascend device through a native PyNative context.

    This context is also available as ``msadapter.npu.device``. Exiting restores
    the previous device, including on exceptions and in nested scopes. For a
    CPU context, use ``msadapter.device("cpu")``.

    Args:
        device (int, str, msadapter.device or None): Device index or an Ascend
            descriptor, such as ``"cuda:0"`` or ``"npu:0"``. An explicit index
            takes priority. Without an index, use the current Ascend index,
            or zero if the current device type is different. A negative integer
            or ``None`` makes this context a no-op.

    Examples:
        >>> import msadapter as torch
        >>> with torch.npu.device(0):
        ...     value = torch.empty(2)
    """

    def __init__(self, device: Any):  # pylint: disable=redefined-outer-name
        if device is None:
            self.idx = -1
        elif isinstance(device, int):
            self.idx = device
        else:
            target, index = _device_target_and_index(device)
            if target != "Ascend":
                raise ValueError(f"Expected a cuda or npu device, but got {device}")
            self.idx = index

    def __enter__(self):
        if self.idx < 0:
            return None
        count = device_count()
        if self.idx >= count:
            raise RuntimeError(f"Invalid NPU device index {self.idx}, available device count is {count}")
        self._context = mindspore.DeviceCtx("Ascend", self.idx)
        self._context.__enter__()
        return None

    def __exit__(self, type: Any, value: Any, traceback: Any):
        if self.idx >= 0:
            return self._context.__exit__(type, value, traceback)
        return False

def synchronize():
    return mindspore.hal.synchronize()

def _try_initial_ascend():
    x = mindspore.tensor(1)
    _ = mindspore.ops.add(x, 0)


def memory_stats(device_target=None):
    """Return Adapter allocation statistics for the selected native backend."""
    res = mindspore.hal.memory_stats(device_target)
    if not res:
        _try_initial_ascend()
        res = mindspore.hal.memory_stats(device_target)

    stats = {
        "allocated_bytes.all.peak": res.get("max_allocated_memory", 0),
        "allocated_bytes.all.current": res.get("total_allocated_memory", 0),
        "num_alloc_retries": 0
    }
    return stats


def max_memory_allocated(device_target=None):
    res = mindspore.hal.memory_stats()
    if not res:
        _try_initial_ascend()
        res = mindspore.hal.memory_stats(device_target)

    return res.get("max_allocated_memory", 0)


def mem_get_info(device: Union[Device, int] = None) -> Tuple[int, int]:  # pylint: disable=redefined-outer-name
    if not isinstance(device, int):
        device = mindspore.context.get_context("device_id")

    res = mindspore.hal.get_device_properties(device)
    if res.total_memory == 0:
        _try_initial_ascend()
        res = mindspore.hal.get_device_properties(device)

    return (res.free_memory, res.total_memory)


def reset_peak_memory_stats(device_target=None):
    mindspore.runtime.reset_peak_memory_stats()

def is_initialized():
    return True

def set_stream(stream):  # pylint: disable=redefined-outer-name
    mindspore.runtime.set_cur_stream(stream)

def _is_compiled():
    return False

def get_device_name(device=None):  # pylint: disable=redefined-outer-name
    return "Ascend"

def set_compile_mode(jit_compile: bool):
    pass

def _lazy_init():
    return True

def _sleep(cycles):
    pass
