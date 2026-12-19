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
"""Check accelerator discovery without allocating device tensors."""
from unittest.mock import patch
import pytest
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark
from tests.msadapter.ut.test_public_exports import _run_python


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("supported,check,count,expected", [
    (False, False, 8, False), (False, True, 8, False),
    (True, False, 0, True), (True, True, 0, False), (True, True, 2, True),
])
def test_current_accelerator(supported, check, count, expected):
    """
    Feature: Accelerator discovery.
    Description: Separate backend support from optional device-count queries.
    Expectation: No CPU fallback or index; default query does not query drivers.
    """
    module = msa.accelerator
    with patch.object(module, "MSContext") as native, patch.object(module.ascend, "device_count") as devices:
        native.get_instance.return_value.is_pkg_support_device.return_value = supported
        devices.return_value = count
        result = module.current_accelerator(check_available=check)
        native.get_instance.return_value.is_pkg_support_device.assert_called_once_with("Ascend")
        if supported and check:
            devices.assert_called_once_with()
        else:
            devices.assert_not_called()
        if expected:
            assert isinstance(result, msa.device)
            assert result.type == "npu"
            assert result.index is None
        else:
            assert result is None


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_accelerator_query_error():
    """
    Feature: Query errors.
    Description: Simulate a native driver query failure.
    Expectation: Preserve the error rather than fabricate availability.
    """
    module = msa.accelerator
    with patch.object(module, "MSContext") as native, patch.object(module.ascend, "device_count") as devices:
        native.get_instance.return_value.is_pkg_support_device.return_value = True
        driver_error = RuntimeError("driver query failed")
        devices.side_effect = driver_error
        with pytest.raises(RuntimeError, match="driver query failed") as raised:
            module.current_accelerator(check_available=True)
        devices.assert_called_once_with()
        assert raised.value is driver_error


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_accelerator_exports(tmp_path):
    """
    Feature: Public query export.
    Description: Access parent attributes before importing accelerator submodules.
    Expectation: All aliases expose the same callable and index-free result.
    """
    _run_python(tmp_path, """
import importlib
from mindspore import msadapter as msa
import torch

for frontend in (msa, importlib.import_module("msadapter"), torch):
    assert hasattr(frontend, "accelerator")
    assert callable(frontend.accelerator.current_accelerator)
canonical = msa.accelerator.current_accelerator
for namespace in ("mindspore.msadapter", "msadapter", "torch"):
    module = importlib.import_module(namespace + ".accelerator")
    assert module.current_accelerator is canonical
    result = module.current_accelerator()
    assert result is None or (result.type == "npu" and result.index is None)
""")
