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
"""Regression coverage for the __name__ exposed by msadapter OpOverload."""

from mindspore.msadapter._ops import OpOverload
from mindspore.msadapter.ops.comparison import _topk_op
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_opoverload_name_matches_pytorch_convention():
    """
    Feature: OpOverload.__name__.
    Description: Build operator overloads with aten and prim qualified names.
    Expectation: The name drops the namespace like PyTorch's aten.topk.default -> topk.default.
    """
    assert OpOverload("aten.topk.default").__name__ == "topk.default"
    assert OpOverload("aten.add.Tensor").__name__ == "add.Tensor"
    assert OpOverload("prim::device").__name__ == "device"
    assert OpOverload().__name__ == ""


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_topk_op_has_name_for_trace_logging():
    """
    Feature: TopK overload object name.
    Description: Read __name__ from the adapter TopK overload used by auto_offload tracing.
    Expectation: It returns topk.default without an AttributeError.
    """
    assert _topk_op.__name__ == "topk.default"
