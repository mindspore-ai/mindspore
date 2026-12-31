# Copyright 2026 Huawei Technologies Co., Ltd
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
"""PyTorch-compatible device events backed by the MindSpore runtime."""

from itertools import count

from mindspore._c_expression import Event as _NativeEvent
from mindspore._c_expression import Stream as _NativeStream
from mindspore._c_expression import current_stream as _native_current_stream
from mindspore.runtime.event import Event as _RuntimeEvent

from msadapter.types import device as _device  # pylint: disable=wrong-import-order

_DEVICE_NAMES = {"npu": "NPU", "cpu": "CPU", "meta": "META"}
_EVENT_IDS = count(1)
_STREAM_DEVICE_TYPES = {"Ascend": "npu", "CPU": "cpu"}


def _check_bool(name, value):
    """Validate one boolean Event constructor keyword argument."""
    if not isinstance(value, bool):
        raise TypeError(f"Event(): argument '{name}' must be bool, not {type(value).__name__}")


def _accelerator_available():
    """Return whether the loaded MindSpore package supports the Ascend accelerator."""
    from msadapter.accelerator import current_accelerator
    return current_accelerator() is not None


def _canonical_device_type(device):
    """Resolve a PyTorch Event device descriptor to its canonical device type."""
    if device is None:
        return "npu" if _accelerator_available() else "cpu"
    if isinstance(device, bool) or not isinstance(device, (str, int, _device)):
        raise TypeError(
            f"Event(): argument 'device' must be torch.device, not {type(device).__name__}")
    if isinstance(device, int) and device < 0:
        raise RuntimeError("Device index must not be negative")
    try:
        from msadapter._device import _parse_device
        target, _ = _parse_device(device)
    except (TypeError, ValueError) as err:
        raise RuntimeError(str(err)) from err
    if target == "Ascend":
        if not _accelerator_available():
            raise RuntimeError("MindSpore is not linked with support for Ascend devices")
        return "npu"
    if target == "CPU":
        return "cpu"
    return "meta"


def _stream_device_type(stream):
    """Return the lower-case PyTorch device type of a MindSpore runtime stream."""
    name = getattr(stream, "device_name", "")
    return _STREAM_DEVICE_TYPES.get(name, name.lower())


def _raise_stream_mismatch(event_type, stream_type, role):
    """Raise the PyTorch-compatible stream/event device mismatch error."""
    raise RuntimeError(
        f"Event device type {_DEVICE_NAMES[event_type]} does not match "
        f"{role} stream's device type {_DEVICE_NAMES.get(stream_type, stream_type.upper())}.")


class Event(_RuntimeEvent):
    """PyTorch-compatible ``torch.Event`` with generic device semantics."""

    def __init__(self, device=None, *, enable_timing=False, blocking=False, interprocess=False):  # pylint: disable=super-init-not-called
        _check_bool("enable_timing", enable_timing)
        _check_bool("blocking", blocking)
        _check_bool("interprocess", interprocess)
        self._device_type = _canonical_device_type(device)
        self._device_index = -1
        self._enable_timing = enable_timing
        self._interprocess = interprocess
        self._recorded = False
        self._event_id = 0
        # Initialize the pybind base directly. The runtime wrapper has a CPU-only
        # early-return path that skips __init__ and makes the first event unusable.
        _NativeEvent.__init__(self, enable_timing, blocking)

    @property
    def device(self):
        """Return the event device; an unrecorded event has no concrete stream index."""
        if self._device_index < 0:
            return _device(self._device_type)
        return _device(self._device_type, self._device_index)

    @property
    def event_id(self):
        """Return 0 before record and a unique backend handle id after record."""
        return self._event_id

    def _resolve_stream(self, stream, operation):
        if stream is None:
            stream = _native_current_stream()
        elif not isinstance(stream, _NativeStream):
            raise TypeError(
                f"For '{operation}', the argument 'stream' should be Stream, "
                f"but got {type(stream)}.")
        return stream

    def record(self, stream=None):
        """Record the event on ``stream`` or the current device stream."""
        if stream is None and self._device_type in ("cpu", "meta"):
            raise RuntimeError(f"{self._device_type} backend doesn't support events.")
        stream = self._resolve_stream(stream, "record")
        stream_type = _stream_device_type(stream)
        if stream_type != self._device_type:
            _raise_stream_mismatch(self._device_type, stream_type, "recording")
        if self._device_type in ("cpu", "meta"):
            raise RuntimeError(f"{self._device_type} backend doesn't support events.")
        _NativeEvent.record(self, stream)
        self._recorded = True
        self._device_index = stream.device_id
        if self._event_id == 0:
            self._event_id = next(_EVENT_IDS)

    def wait(self, stream=None):
        """Make ``stream`` wait for this event; unrecorded events are no-ops."""
        if not self._recorded:
            return None
        stream = self._resolve_stream(stream, "wait")
        stream_type = _stream_device_type(stream)
        if stream_type != self._device_type:
            _raise_stream_mismatch(self._device_type, stream_type, "blocking")
        _NativeEvent.wait(self, stream)
        return None

    def synchronize(self):
        """Wait for this event to complete; unrecorded events are no-ops."""
        if not self._recorded or self._device_type in ("cpu", "meta"):
            return None
        _NativeEvent.synchronize(self)
        return None

    def query(self):
        """Return whether the event is unrecorded or all captured work has completed."""
        if not self._recorded or self._device_type in ("cpu", "meta"):
            return True
        return _NativeEvent.query(self)

    def elapsed_time(self, end_event):
        """Return elapsed milliseconds between two recorded timing events."""
        # pylint: disable=protected-access
        expected = "torch.Event" if type(self) is Event else "torch.cuda.Event"  # pylint: disable=unidiomatic-typecheck
        if type(end_event) is not type(self):
            raise RuntimeError(f"expected other to be a {expected} object")
        if end_event._device_type != self._device_type:
            raise RuntimeError(
                f"Event device type {_DEVICE_NAMES[self._device_type]} does not match "
                f"other's device type {_DEVICE_NAMES[end_event._device_type]}.")
        if not (self._enable_timing and end_event._enable_timing):
            raise ValueError("Both events must be created with argument 'enable_timing=True'.")
        if not (self._recorded and end_event._recorded):
            raise ValueError("Both events must be recorded before calculating elapsed time.")
        if not (self.query() and end_event.query()):
            raise RuntimeError("Both events must be completed before calculating elapsed time.")
        return _NativeEvent.elapsed_time(self, end_event)

    def ipc_handle(self):
        """Reject IPC handles explicitly; the runtime does not support event IPC."""
        raise NotImplementedError(
            "torch.Event ipc is not supported yet, please open an issue if you need this!")

    @classmethod
    def from_ipc_handle(cls, device, ipc_handle):  # pylint: disable=redefined-outer-name,unused-argument
        """Reject IPC handles explicitly; the runtime does not support event IPC."""
        raise NotImplementedError(
            "torch.Event ipc is not supported yet, please open an issue if you need this!")

    def __repr__(self):
        flag = 1 if self._enable_timing else 0
        return (f"torch.Event device_type={self._device_type}, device_index={self._device_index}, "
                f"event_flag={flag}, event_id={self.event_id}")
