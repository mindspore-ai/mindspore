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
"""Regression coverage for msadapter.get_device_module on npu/cpu aliases."""

import pytest
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_get_device_module_for_npu_and_cpu_aliases():
    """
    Feature: get_device_module device lookup.
    Description: Query the device module with cuda/npu/cpu names and device descriptors.
    Expectation: All supported aliases resolve to the adapter device module.
    """
    assert msa.get_device_module("cuda") is msa.cuda
    assert msa.get_device_module("npu") is msa.cuda
    assert msa.get_device_module("npu:0") is msa.cuda
    assert msa.get_device_module("cuda:0") is msa.cuda
    assert msa.get_device_module("cpu") is msa.cuda
    assert msa.get_device_module(msa.device("npu:0")) is msa.cuda
    assert msa.get_device_module(msa.device("cuda:0")) is msa.cuda
    assert msa.get_device_module() is msa.cuda


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_get_device_module_rejects_invalid_value():
    """
    Feature: get_device_module argument validation.
    Description: Pass a non-device value to get_device_module.
    Expectation: RuntimeError is raised with the existing invalid-value message.
    """
    with pytest.raises(RuntimeError, match="Invalid value of device"):
        msa.get_device_module(123)
