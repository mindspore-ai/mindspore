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
"""Discover the Ascend accelerator supported by the Adapter frontend.

Only current_accelerator is implemented here. The existence of this namespace
does not imply support for other PyTorch accelerator APIs.
"""
from typing import Optional

from msadapter.types import device
from mindspore._c_expression import MSContext
from mindspore.device_context import ascend


def current_accelerator(check_available: bool = False) -> Optional[device]:
    """Return an index-free NPU descriptor, or None when Ascend is unsupported.

    The default query only checks the native package's loaded backend support;
    it does not select a device or query the driver for a device count.
    With ``check_available=True``, also require at least one visible device.
    Native driver query errors propagate rather than being reported as absence.
    This query does not imply support for optional attention implementations.
    """
    if not MSContext.get_instance().is_pkg_support_device("Ascend"):
        return None
    if check_available and ascend.device_count() == 0:
        return None
    return device("npu")


def is_available() -> bool:
    """Return whether the current accelerator is available at runtime.

    Mirrors ``torch.accelerator.is_available``: the accelerator must be supported
    by the build and at least one device must be visible.
    """
    return current_accelerator(check_available=True) is not None


def current_stream(device=None, /):  # pylint: disable=redefined-outer-name
    """Return the currently selected stream for the current accelerator.

    ``device`` is accepted for PyTorch compatibility; ``msadapter.cuda`` owns the
    stream of the active Ascend device.
    """
    import msadapter  # pylint: disable=import-outside-toplevel

    if device is not None:
        return msadapter.cuda.current_stream(device)
    return msadapter.cuda.current_stream()
