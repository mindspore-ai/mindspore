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
"""Test the optional FX deferred-runtime-assert import boundary."""

import inspect

import pytest

# Install MSAdapter's Torch proxy before importing redirected modules.
# pylint: disable=wrong-import-order
from mindspore import msadapter
from tests.mark_utils import arg_mark
from torch.fx.passes.runtime_assert import insert_deferred_runtime_asserts
# pylint: enable=wrong-import-order


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_runtime_assert_import_and_signature():
    """Expose the exact function imported by HyperParallel graph tracing."""
    assert msadapter.__name__.endswith("msadapter")
    parameters = inspect.signature(insert_deferred_runtime_asserts).parameters
    assert list(parameters) == ["gm", "shape_env", "name", "export"]
    assert parameters["export"].default is False


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_runtime_assert_execution_fails_explicitly():
    """Do not mutate a graph when symbolic-shape support is unavailable."""
    with pytest.raises(NotImplementedError, match="deferred runtime assertions"):
        insert_deferred_runtime_asserts(gm=object(), shape_env=object(), name="attnres")
