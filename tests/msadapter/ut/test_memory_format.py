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
"""Regression coverage for memory_format on Tensor.clone and Tensor.to."""

import mindspore as ms
import pytest
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_clone_accepts_memory_format():
    """
    Feature: Tensor.clone memory_format.
    Description: Clone a tensor with preserve and contiguous memory formats.
    Expectation: The clone keyword is accepted and equals the source tensor.
    """
    ms.set_device("CPU")
    tensor = msa.tensor([[1.0, 2.0], [3.0, 4.0]])
    expected = tensor.asnumpy().tolist()
    for memory_format in (msa.contiguous_format, msa.preserve_format):
        result = tensor.clone(memory_format=memory_format)
        assert result.asnumpy().tolist() == expected
        assert result is not tensor


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_torch_clone_accepts_memory_format():
    """
    Feature: torch.clone memory_format.
    Description: Call the functional clone with a contiguous memory format.
    Expectation: The keyword is accepted and the result matches the input.
    """
    ms.set_device("CPU")
    tensor = msa.tensor([1.0, 2.0, 3.0])
    result = msa.clone(tensor, memory_format=msa.contiguous_format)
    assert result.asnumpy().tolist() == [1.0, 2.0, 3.0]


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_to_accepts_memory_format():
    """
    Feature: Tensor.to memory_format.
    Description: Convert dtype with a contiguous memory format request.
    Expectation: The keyword is consumed and the dtype conversion is applied.
    """
    ms.set_device("CPU")
    tensor = msa.tensor([1.0, 2.0])
    result = tensor.to(dtype=msa.float32, memory_format=msa.contiguous_format)
    assert result.dtype == msa.float32
    assert result.asnumpy().tolist() == [1.0, 2.0]


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_unsupported_memory_format_is_rejected():
    """
    Feature: memory_format validation.
    Description: Pass a channels_last memory format to clone.
    Expectation: ValueError reports that the format is unsupported.
    """
    ms.set_device("CPU")
    tensor = msa.tensor([1.0])
    with pytest.raises(ValueError, match="Unsupported memory_format"):
        tensor.clone(memory_format=msa.channels_last)
