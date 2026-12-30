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
def test_is_current_stream_capturing_reads_runtime_config():
    """
    Feature: cuda.is_current_stream_capturing runtime query.
    Description: Mock the native kernel-launch capture switch.
    Expectation: The boolean result follows get_enable_kernel_launch_capture().
    """
    with patch.object(msa.cuda, "_c_expression") as expression:
        get_instance = expression.RuntimeConf.get_instance.return_value
        get_enable = get_instance.get_enable_kernel_launch_capture
        get_enable.return_value = 1
        assert msa.cuda.is_current_stream_capturing() is True
        get_enable.return_value = 0
        assert msa.cuda.is_current_stream_capturing() is False
