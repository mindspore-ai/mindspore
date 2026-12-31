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
"""Contract tests for the PyTorch-compatible ``mark_dynamic`` shape marker."""
# pylint: disable=wrong-import-order

# Inspect the metadata attributes intentionally attached to Tensor objects.
# pylint: disable=protected-access

import pytest

from mindspore import msadapter as msa
from msadapter._dynamo import decorators as msa_decorators
from torch._dynamo import forbid_in_graph, mark_dynamic


def test_mark_dynamic_records_indices_ranges_and_hints():
    """
    Feature: Dynamic dimension metadata recording.
    Description: Mark one dimension with range and hint overrides, then mark it again.
    Expectation: Metadata matches PyTorch attributes and preserves prior entries.
    """
    assert mark_dynamic is msa_decorators.mark_dynamic
    assert forbid_in_graph is msa_decorators.forbid_in_graph
    assert "forbid_in_graph" in __import__("msadapter._dynamo", fromlist=["__all__"]).__all__
    assert mark_dynamic._dynamo_forbidden is True
    tensor = msa.tensor([1.0, 2.0, 3.0])
    mark_dynamic(tensor, 0, min=1, max=8, hint_override=4)
    assert tensor._dynamo_dynamic_indices == {0}
    assert tensor._dynamo_hint_overrides == {0: 4}
    assert tensor._has_dynamo_dim_marking is True
    ranges = {(item.dim, item.min, item.max) for item in tensor._dynamo_dynamic_range}
    assert ranges == {(0, 1, 8)}
    assert tensor._specialize_on == {0: []}
    assert tensor.tolist() == [1.0, 2.0, 3.0]

    mark_dynamic(tensor, 0, min=2, max=10, hint_override=6)
    assert tensor._dynamo_dynamic_indices == {0}
    assert tensor._dynamo_hint_overrides == {0: 6}
    ranges = {(item.dim, item.min, item.max) for item in tensor._dynamo_dynamic_range}
    assert ranges == {(0, 1, 8), (0, 2, 10)}


def test_mark_dynamic_accepts_list_and_tuple_indices_and_specialization():
    """
    Feature: Multiple dimensions and specialization metadata.
    Description: Mark list and tuple indices with per-dimension specialization predicates.
    Expectation: Each dimension stores independent hints and specialization entries.
    """
    predicates = [lambda size: size == 8]
    tensor = msa.tensor([[1.0, 2.0], [3.0, 4.0]])
    mark_dynamic(tensor, [0, 1], specialize_on=predicates)
    assert tensor._dynamo_dynamic_indices == {0, 1}
    assert tensor._specialize_on == {0: predicates, 1: predicates}
    assert {(item.dim, item.min, item.max) for item in tensor._dynamo_dynamic_range} == {
        (0, None, None), (1, None, None)}
    assert tensor._has_dynamo_dim_marking is True

    other = msa.tensor([1.0, 2.0])
    mark_dynamic(other, (0,), hint_override=2)
    assert other._dynamo_dynamic_indices == {0}
    assert other._specialize_on == {0: []}
    assert other._has_dynamo_dim_marking is True


class _WrapperTensor(msa.Tensor):
    """Traceable wrapper subclass carrying two inner tensors of different ranks."""

    def __new__(cls, inner, other=None):
        tensor = msa.Tensor._make_subclass(cls, inner)
        tensor._inner = inner
        tensor._other = msa.tensor([5.0, 6.0]) if other is None else other
        return tensor

    def __init__(self, inner, other=None):
        pass

    def __tensor_flatten__(self):
        return ["_inner", "_other"], None

    @staticmethod
    def __tensor_unflatten__(inner_tensors, meta, outer_size, outer_stride):
        del meta, outer_size, outer_stride
        return _WrapperTensor(inner_tensors["_inner"], inner_tensors["_other"])


def test_mark_dynamic_mirrors_same_rank_inner_tensors_of_wrapper_subclass():
    """
    Feature: Traceable wrapper subclass propagation.
    Description: Mark a dimension on a wrapper with same-rank and lower-rank inner tensors.
    Expectation: Only the same-rank inner tensor is marked, with min/max but no hint override.
    """
    wrapper = _WrapperTensor(msa.tensor([[1.0, 2.0], [3.0, 4.0]]))
    mark_dynamic(wrapper, 0, min=1, max=5, hint_override=3)
    assert wrapper._dynamo_dynamic_indices == {0}
    assert wrapper._dynamo_hint_overrides == {0: 3}
    assert wrapper._inner._dynamo_dynamic_indices == {0}
    assert {(item.dim, item.min, item.max) for item in wrapper._inner._dynamo_dynamic_range} == {(0, 1, 5)}
    assert wrapper._inner._dynamo_hint_overrides == {}
    assert not hasattr(wrapper._other, "_dynamo_dynamic_indices")

    wrapper._other = 1
    with pytest.raises(AssertionError, match="expected Tensor or OpaqueBase"):
        mark_dynamic(wrapper, 1)


def test_forbid_in_graph_marks_callables():
    """
    Feature: TorchDynamo ``forbid_in_graph`` helper.
    Description: Mark one callable and a sequence of callables, and pass a non-callable.
    Expectation: Callables receive the marker and invalid inputs raise AssertionError.
    """
    def first():
        return 1

    def second():
        return 2

    assert msa_decorators.forbid_in_graph(first) is first
    assert first._dynamo_forbidden is True
    marked = msa_decorators.forbid_in_graph([first, second])
    assert marked == [first, second]
    assert second._dynamo_forbidden is True
    with pytest.raises(AssertionError, match="applies only to callables"):
        msa_decorators.forbid_in_graph(1)


def test_mark_dynamic_rejects_invalid_index_types():
    """
    Feature: Argument validation.
    Description: Pass unsupported scalar index types and nested invalid entries.
    Expectation: PyTorch raises AssertionError naming the unsupported type.
    """
    tensor = msa.tensor([1.0, 2.0])
    for invalid in (None, 1.5, "0", {0: 1}):
        with pytest.raises(AssertionError, match="Expected index to be int"):
            mark_dynamic(tensor, invalid)
    assert not hasattr(tensor, "_dynamo_dynamic_indices")
    assert not hasattr(tensor, "_has_dynamo_dim_marking")
    marks = []
    tensor2 = msa.tensor([1.0, 2.0])
    with pytest.raises(AssertionError, match="Expected index to be int"):
        mark_dynamic(tensor2, [0, None])
    marks.append(tensor2._dynamo_dynamic_indices)
    assert marks == [{0}]
