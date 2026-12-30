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
"""Regression coverage for Tensor.is_inference and torch.is_inference."""

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_is_inference_on_regular_tensor():
    """
    Feature: Tensor.is_inference.
    Description: Query a CPU tensor created outside inference_mode.
    Expectation: The tensor is not an inference tensor and keeps its version counter.
    """
    ms.set_device("CPU")
    tensor = msa.tensor([1.0, 2.0])
    assert tensor.is_inference() is False
    assert msa.is_inference(tensor) is False
    assert tensor._version == 0  # pylint: disable=protected-access


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_is_inference_inside_inference_mode():
    """
    Feature: Tensor.is_inference under inference_mode.
    Description: Create a tensor inside MSAdapter's inference_mode context.
    Expectation: MSAdapter does not create inference tensors, so the version counter stays accessible.
    """
    ms.set_device("CPU")
    with msa.inference_mode():
        tensor = msa.tensor([3.0])
        assert tensor.is_inference() is False
        assert msa.is_inference(tensor) is False
        assert tensor._version == 0  # pylint: disable=protected-access
    assert tensor.is_inference() is False


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_is_inference_is_method_only():
    """
    Feature: Tensor.is_inference availability.
    Description: Check the callable surface exported on Tensor and at module level.
    Expectation: Tensor.is_inference is callable and torch.is_inference delegates to it.
    """
    ms.set_device("CPU")
    assert callable(getattr(msa.Tensor, "is_inference", None))
    tensor = msa.tensor(1.0)
    assert msa.is_inference(tensor) is tensor.is_inference()
