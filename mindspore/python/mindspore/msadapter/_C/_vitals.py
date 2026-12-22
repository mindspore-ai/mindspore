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
"""Process-local runtime statistics exposed by the Torch frontend."""

import atexit
import os
import sys
from typing import Union


_String = Union[str, bytes, bytearray]
# Track only attributes written through this frontend. Native libraries report their own counters.
_VITALS = {}
_enabled = bool(os.getenv("TORCH_VITAL"))


def vitals_enabled() -> bool:
    """Return whether a nonempty TORCH_VITAL has enabled statistics in this process."""
    global _enabled  # pylint: disable=global-statement
    if not _enabled and os.getenv("TORCH_VITAL"):
        _enabled = True
    return _enabled


def _as_bytes(value: _String) -> bytes:
    """Match the string arguments of the Torch binding, even when collection is disabled."""
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    raise TypeError("set_vital() expects three string arguments")


def set_vital(vital: _String, attr: _String, value: _String, /) -> bool:
    """Record the latest value of a named attribute and return whether it was stored."""
    key = (_as_bytes(vital), _as_bytes(attr))
    data = _as_bytes(value)
    if not vitals_enabled():
        return False
    _VITALS[key] = data
    return True


def _format_vitals() -> bytes:
    if not vitals_enabled():
        return b""
    return b"".join(
        b"[TORCH_VITAL] " + name + b"." + attr + b"\t\t " + value + b"\n"
        for (name, attr), value in _VITALS.copy().items()
    )


def read_vitals() -> str:
    """Return the recorded attributes in Torch's line format, or an empty string if disabled."""
    return _format_vitals().decode("utf-8")


@atexit.register
def _report_vitals():
    data = _format_vitals()
    if data and sys.stdout is not None:
        sys.stdout.write(data.decode("utf-8", errors="replace"))
