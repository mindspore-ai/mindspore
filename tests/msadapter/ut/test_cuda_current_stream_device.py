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
"""Regression coverage for the optional device argument of cuda.current_stream."""

import mindspore as ms
import pytest
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_current_stream_accepts_device_aliases():
    """
    Feature: cuda.current_stream(device).
    Description: Pass npu device names, descriptors and the current device index.
    Expectation: The call is accepted and returns the same stream as the no-argument form.
    """
    ms.set_device("CPU")
    msa.cuda.current_stream()  # first call initializes runtime stream state
    expected = msa.cuda.current_stream()
    assert msa.cuda.current_stream("npu:0") == expected
    assert msa.cuda.current_stream(msa.device("npu:0")) == expected
    assert msa.cuda.current_stream(0) == expected
    assert msa.npu.current_stream("npu:0") == expected


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_current_stream_rejects_another_device():
    """
    Feature: cuda.current_stream device validation.
    Description: Request a different device index and a CPU device.
    Expectation: ValueError explains that the request does not match the current device.
    """
    ms.set_device("CPU")
    current_id = ms.context.get_context("device_id")
    with pytest.raises(ValueError, match="does not match the current device"):
        msa.cuda.current_stream(current_id + 1)
    with pytest.raises(ValueError, match="Expected a cuda or npu device"):
        msa.cuda.current_stream("cpu")
