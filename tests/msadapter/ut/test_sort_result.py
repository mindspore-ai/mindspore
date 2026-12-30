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
"""Regression coverage for the named fields of torch.sort / Tensor.sort results."""

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_torch_sort_exposes_values_and_indices():
    """
    Feature: torch.sort result named fields.
    Description: Sort a tensor with torch.sort and read values/indices as named fields.
    Expectation: The result supports both named access and tuple unpacking.
    """
    ms.set_device("CPU")
    tensor = msa.tensor([3.0, 1.0, 2.0])
    result = msa.sort(tensor)
    assert result.values is tuple(result)[0]
    assert result.indices is tuple(result)[1]
    values, indices = result
    assert values.tolist() == [1.0, 2.0, 3.0]
    assert indices.tolist() == [1, 2, 0]


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_tensor_sort_method_exposes_values():
    """
    Feature: Tensor.sort result named fields.
    Description: Call Tensor.sort with a keyword dimension and descending order.
    Expectation: The result exposes values and indices like PyTorch's return type.
    """
    ms.set_device("CPU")
    tensor = msa.tensor([[1.0, 4.0], [3.0, 2.0]])
    result = tensor.sort(dim=1, descending=True)
    assert result.values.tolist() == [[4.0, 1.0], [3.0, 2.0]]
    assert result.indices.tolist() == [[1, 0], [0, 1]]


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_sort_result_supports_positional_dim_and_out():
    """
    Feature: torch.sort positional arguments.
    Description: Pass dim positionally to torch.sort and use the result tuple.
    Expectation: Sorting along the requested dimension keeps named field access.
    """
    ms.set_device("CPU")
    tensor = msa.tensor([3.0, 1.0, 2.0])
    result = msa.sort(tensor, 0, True)
    assert result.values.tolist() == [3.0, 2.0, 1.0]
    assert result.indices.tolist() == [0, 2, 1]
