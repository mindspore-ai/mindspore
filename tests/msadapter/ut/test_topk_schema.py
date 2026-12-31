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
"""Regression coverage for the TopK operator schema consumed by auto_offload."""

from mindspore.msadapter.ops.comparison import _topk_op
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_topk_schema_is_mutable_and_arguments():
    """
    Feature: _TopkOp._schema completeness.
    Description: Read the fields auto_offload uses for mutation detection.
    Expectation: is_mutable is False and arguments is an empty tuple.
    """
    schema = _topk_op._schema  # pylint: disable=protected-access
    assert schema.is_mutable is False
    assert isinstance(schema.arguments, tuple)
    assert not schema.arguments
    assert len(schema.returns) == 2


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_auto_offload_mutation_detection_path():
    """
    Feature: auto_offload mutation check compatibility.
    Description: Replay the shape of HyperParallel's _mutated_tensor_ids schema access.
    Expectation: The non-mutable TopK overload yields no mutated tensor ids.
    """
    mutated = set()
    if hasattr(_topk_op, "_schema") and _topk_op._schema.is_mutable:  # pylint: disable=protected-access
        mutated.update(range(len(_topk_op._schema.arguments)))  # pylint: disable=protected-access
    assert not mutated
