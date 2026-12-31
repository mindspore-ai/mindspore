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

"""Helpers for Ascend system tests."""

import os
from pathlib import Path


def is_abi1_without_internal_kernels():
    """Check for the Ascend ABI 1 build that omits the bundled internal kernels."""
    import mindspore as ms

    # cmake/ascend_variables.cmake disables the bundled ABI 0 library for ABI 1.
    # A missing plugin on ABI 0 or a partially installed bundle must still fail.
    if not hasattr(ms, "compiled_with_cxx11_abi") or not ms.compiled_with_cxx11_abi():
        return False
    ascend = Path(ms.__file__).resolve().parent / "lib" / "plugin" / "ascend"
    return ascend.is_dir() and not any(os.path.lexists(ascend / name) for name in (
        "libmindspore_internal_kernels.so", "ms_kernels_internal"))
