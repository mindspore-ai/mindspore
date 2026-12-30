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
"""Check torch.accelerator is_available and current_stream compatibility."""

from unittest.mock import patch

import pytest
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("supported,count,expected", [
    (False, 8, False),
    (True, 0, False),
    (True, 2, True),
])
def test_accelerator_is_available(supported, count, expected):
    """
    Feature: Accelerator availability.
    Description: Combine backend support and visible device count.
    Expectation: Availability requires Ascend support and at least one visible device.
    """
    module = msa.accelerator
    with patch.object(module, "MSContext") as native, patch.object(module.ascend, "device_count") as devices:
        native.get_instance().is_pkg_support_device.return_value = supported
        devices.return_value = count
        assert module.is_available() is expected
        native.get_instance().is_pkg_support_device.assert_called_once_with("Ascend")
        if supported:
            devices.assert_called_once_with()
        else:
            devices.assert_not_called()


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_accelerator_current_stream_delegates():
    """
    Feature: Accelerator current stream query.
    Description: Call current_stream with and without a device argument.
    Expectation: The adapter delegates to the cuda-compatible device module.
    """
    module = msa.accelerator
    with patch.object(msa.cuda, "current_stream", return_value="sentinel-stream") as stream:
        assert module.current_stream() == "sentinel-stream"
        stream.assert_called_once_with()
        stream.reset_mock()
        assert module.current_stream("npu:0") == "sentinel-stream"
        stream.assert_called_once_with("npu:0")
