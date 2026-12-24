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
"""Test the optional torch.nn.utils.stateless import boundary."""

import inspect

import pytest

# Install MSAdapter's Torch proxy before importing redirected modules.
# pylint: disable=wrong-import-order
from mindspore import msadapter
from tests.mark_utils import arg_mark
from torch.nn.utils import stateless
# pylint: enable=wrong-import-order

# pylint: disable=protected-access


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_stateless_import_and_signature():
    """Expose the private reparametrization helper imported by graph_tracer."""
    assert msadapter.__name__.endswith("msadapter")
    assert list(inspect.signature(stateless._reparametrize_module).parameters) == [
        "module",
        "parameters_and_buffers",
        "tie_weights",
        "strict",
        "stack_weights",
    ]


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_stateless_execution_fails_explicitly():
    """Do not silently rebind model state without PyTorch semantics."""
    with pytest.raises(NotImplementedError, match="stateless module rebinding"):
        with stateless._reparametrize_module(object(), {}):
            pass
