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
"""Deterministic uninitialized-memory fill for empty-like PyNative factories (N17)."""

import os
import subprocess
import sys

from tests.mark_utils import arg_mark

_CONTEXT = """
import numpy as np
import mindspore as ms
from mindspore.common import dtype as mstype
from mindspore import mint
from mindspore import msadapter as msa

{deterministic_setting}
ms.set_device({device!r})
ms.set_context(mode=ms.PYNATIVE_MODE)

try:
    import torch
except ImportError:
    torch = None
    deterministic_module = msa.utils.deterministic
else:
    if torch.Tensor is msa.Tensor:
        import torch.utils.deterministic as torch_deterministic
        assert torch.utils.deterministic is msa.utils.deterministic
        assert torch_deterministic is msa.utils.deterministic
        deterministic_module = torch_deterministic
    else:
        deterministic_module = msa.utils.deterministic
"""

_FILL_CHECKS = """
assert deterministic_module.fill_uninitialized_memory is True

for dtype in (mstype.float16, mstype.float32, mstype.float64, mstype.bfloat16):
    value = mint.empty((2, 3), dtype=dtype).asnumpy().astype(np.float32)
    assert np.isnan(value).all(), (dtype, value)

for dtype, expected in (
        (mstype.int8, np.iinfo(np.int8).max),
        (mstype.int16, np.iinfo(np.int16).max),
        (mstype.int32, np.iinfo(np.int32).max),
        (mstype.int64, np.iinfo(np.int64).max),
        (mstype.uint8, np.iinfo(np.uint8).max),
        (mstype.uint16, np.iinfo(np.uint16).max),
        (mstype.uint32, np.iinfo(np.uint32).max),
        (mstype.uint64, np.iinfo(np.uint64).max)):
    value = mint.empty((2, 3), dtype=dtype).asnumpy()
    assert (value == expected).all(), (dtype, value, expected)

value = mint.empty((2, 3), dtype=mstype.bool_).asnumpy()
assert value.dtype == np.bool_ and value.all()

for dtype in (mstype.complex64, mstype.complex128):
    value = mint.empty((2, 3), dtype=dtype).asnumpy()
    assert np.isnan(value.real).all() and (value.imag == 0).all(), (dtype, value)

source = mint.ones((2, 3), dtype=mstype.float32)
assert np.isnan(mint.empty_like(source).asnumpy()).all()
assert np.isnan(source.new_empty((2, 3)).asnumpy()).all()

# Meta tensors have no storage; the fill must be skipped without raising.
assert mint.empty((2, 3), dtype=mstype.float32, device="meta").shape == (2, 3)
assert mint.empty_like(source, device="meta").shape == (2, 3)

# Same contract through the torch frontend used by HyperParallel.
if torch is not None and torch.Tensor is msa.Tensor:
    assert np.isnan(torch.empty((2, 3), dtype=torch.float32).asnumpy()).all()

# Disabling the switch must stop the deterministic fill. The buffer is left
# uninitialized, so only the shape/dtype contract is asserted.
deterministic_module.fill_uninitialized_memory = False
value = mint.empty((2, 3), dtype=mstype.float32)
assert value.shape == (2, 3) and value.dtype == mstype.float32
deterministic_module.fill_uninitialized_memory = True
assert deterministic_module.fill_uninitialized_memory is True
# Changing the switch during execution only affects subsequent empty calls.
assert np.isnan(mint.empty((2, 3), dtype=mstype.float32).asnumpy()).all()
"""

_CPU_DEVICE_CHECKS = """
# On Ascend, device="CPU" outputs are host tensors and must be filled on the host.
src = mint.empty((2, 3), dtype=mstype.float32, device="CPU")
assert np.isnan(mint.empty((2, 3), dtype=mstype.float32, device="CPU").asnumpy()).all()
assert np.isnan(mint.empty_like(src, device="CPU").asnumpy()).all()
assert np.isnan(src.new_empty((2, 3), device="CPU").asnumpy()).all()
"""

_WITHOUT_DETERMINISTIC_CHECKS = """
# torch only fills while deterministic algorithms are enabled. With them off
# the call must succeed and the memory is left uninitialized; only the
# shape/dtype contract is asserted.
value = mint.empty((2, 3), dtype=mstype.float32)
assert value.shape == (2, 3) and value.dtype == mstype.float32
"""


_ADAPTER_DETERMINISTIC = "msa.use_deterministic_algorithms(True)"
_LEGACY_DETERMINISTIC = 'ms.set_context(deterministic="ON")'


def _run_python(tmp_path, device, deterministic_setting, checks):
    """Run one scenario in a fresh process; determinism is a one-shot setting."""
    script = _CONTEXT.format(device=device, deterministic_setting=deterministic_setting) + checks
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["GLOG_v"] = "3"
    result = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=300, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", mem_peak=2048.0)
def test_empty_fill_cpu(tmp_path):
    """
    Feature: Deterministic uninitialized-memory fill (N17).
    Description: Call mint.empty/empty_like/new_empty with determinism enabled on CPU.
    Expectation: Float/complex are NaN, bool is True and integers are their maximum value.
    """
    _run_python(tmp_path, "CPU", _ADAPTER_DETERMINISTIC, _FILL_CHECKS)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=2048.0)
def test_empty_fill_ascend(tmp_path):
    """
    Feature: Deterministic uninitialized-memory fill (N17).
    Description: Call mint.empty/empty_like/new_empty with determinism enabled on Ascend,
        including device="CPU" outputs created from the Ascend frontend.
    Expectation: Device and host outputs follow the torch fill contract.
    """
    _run_python(tmp_path, "Ascend", _ADAPTER_DETERMINISTIC, _FILL_CHECKS + _CPU_DEVICE_CHECKS)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", mem_peak=2048.0)
def test_empty_without_deterministic_cpu(tmp_path):
    """
    Feature: Deterministic uninitialized-memory fill gate (N17).
    Description: Call mint.empty with the fill switch on but determinism disabled.
    Expectation: The call succeeds and returns the requested shape and dtype.
    """
    _run_python(tmp_path, "CPU", "", _WITHOUT_DETERMINISTIC_CHECKS)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", mem_peak=2048.0)
def test_empty_fill_legacy_deterministic_cpu(tmp_path):
    """
    Feature: Deterministic uninitialized-memory fill gate (N17).
    Description: Enable determinism through the legacy set_context interface.
    Expectation: The effective deterministic state gates the fill the same way.
    """
    _run_python(tmp_path, "CPU", _LEGACY_DETERMINISTIC, _FILL_CHECKS)
