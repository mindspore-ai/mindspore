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
"""Test the optional torch._dynamo.source import boundary."""

import inspect

import pytest

# Install MSAdapter's Torch proxy before importing redirected modules.
# pylint: disable=wrong-import-order
from mindspore import msadapter
from tests.mark_utils import arg_mark
from torch._dynamo.source import LocalSource
# pylint: enable=wrong-import-order


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_dynamo_source_import_and_signature():
    """Expose the source type imported by dynamic-shape tracing."""
    assert msadapter.__name__.endswith("msadapter")
    parameters = inspect.signature(LocalSource).parameters
    assert list(parameters) == [
        "local_name",
        "is_input",
        "dynamism",
        "is_derefed_cell_contents",
        "is_varargs",
        "is_varkw",
    ]
    assert parameters["is_input"].default is False
    assert parameters["dynamism"].default is None
    assert parameters["is_derefed_cell_contents"].default is False
    assert parameters["is_varargs"].default is False
    assert parameters["is_varkw"].default is False


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_dynamo_source_execution_fails_explicitly():
    """Do not fabricate Dynamo source metadata without fake tracing support."""
    with pytest.raises(NotImplementedError, match="source metadata"):
        LocalSource("input_0", is_input=True, dynamism=frozenset({"dynamic"}))
