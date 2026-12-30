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
"""Regression coverage for cuda.is_current_stream_capturing."""

from unittest.mock import patch

import pytest
import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_is_current_stream_capturing_default_false():
    """
    Feature: cuda.is_current_stream_capturing.
    Description: Query the capture state when graph capture has not been enabled.
    Expectation: Returns False and does not raise AttributeError.
    """
    ms.set_device("CPU")
    assert msa.cuda.is_current_stream_capturing() is False


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_capture_enabled_without_active_capture():
    """
    Feature: Capture configuration and stream state are independent.
    Description: Enable the runtime option on CPU without entering capture.
    Expectation: A device without capture support always reports False.
    """
    ms.set_device("CPU")
    config = msa.cuda._c_expression.RuntimeConf.get_instance()  # pylint: disable=protected-access
    previous = config.get_enable_kernel_launch_capture()
    try:
        ms.runtime.set_kernel_launch_capture(True)
        assert msa.cuda.is_current_stream_capturing() is False
    finally:
        ms.runtime.set_kernel_launch_capture(previous)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_capture_follows_current_stream():
    """
    Feature: Ascend capture status.
    Description: Simulate capture, switch streams, then end capture on the first stream.
    Expectation: Each query reads the selected native stream and only ACTIVE returns True.
    """
    with patch.object(ms, "get_current_device") as device, patch.object(ms.hal, "is_initialized") as initialized, \
            patch.object(msa.cuda, "current_stream") as stream, patch.object(msa.cuda, "_capture_query") as query:
        device.return_value.device_target = "Ascend"
        initialized.return_value = False
        assert msa.cuda.is_current_stream_capturing() is False
        stream.assert_not_called()
        initialized.return_value = True
        states = {100: 1, 200: 0}

        def get_info(handle, status, model):
            status.contents.value = states[handle]
            return 0

        query.return_value.side_effect = get_info
        stream.return_value.npu_stream = 100
        assert msa.cuda.is_current_stream_capturing() is True
        stream.return_value.npu_stream = 200
        assert msa.cuda.is_current_stream_capturing() is False
        stream.return_value.npu_stream = 100
        states[100] = 0
        assert msa.cuda.is_current_stream_capturing() is False
        states[100] = 2
        assert msa.cuda.is_current_stream_capturing() is False
        query.return_value.side_effect = None
        query.return_value.return_value = 42
        with pytest.raises(RuntimeError, match="aclmdlRICaptureGetInfo failed with error 42"):
            msa.cuda.is_current_stream_capturing()
        query.return_value = None
        assert msa.cuda.is_current_stream_capturing() is False
