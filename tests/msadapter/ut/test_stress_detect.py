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
"""Regression coverage for torch.npu.stress_detect compatibility."""

from unittest.mock import patch

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_stress_detect_is_exposed_on_npu():
    """
    Feature: torch.npu.stress_detect availability.
    Description: Check the callable on both cuda and npu module namespaces.
    Expectation: Both namespaces expose the same callable.
    """
    ms.set_device("CPU")
    detect = getattr(msa.cuda, "stress_detect", None)
    assert callable(detect)
    assert getattr(msa.npu, "stress_detect", None) is detect


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_stress_detect_delegates_to_mindspore_tools():
    """
    Feature: stress_detect forwarding.
    Description: Mock mindspore.tools.stress_detect and call the adapter entry.
    Expectation: The detection type is forwarded and the integer result is returned.
    """
    with patch("mindspore.tools.stress_detect", return_value=0) as detect:
        assert msa.cuda.stress_detect() == 0
        detect.assert_called_once_with("aic")
        detect.reset_mock()
        detect.return_value = 2
        assert msa.cuda.stress_detect("hccs") == 2
        detect.assert_called_once_with("hccs")
