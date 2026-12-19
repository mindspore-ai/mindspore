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
"""Test the optional FX traceback import boundary used by AttnRes setup."""

import inspect

import pytest

import mindspore.msadapter  # noqa: F401
from tests.mark_utils import arg_mark
from torch.fx.traceback import preserve_node_meta


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_fx_traceback_import_and_signature():
    """Expose the metadata context manager imported by graph_tracer."""
    assert list(inspect.signature(preserve_node_meta).parameters) == ["enable"]


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_fx_traceback_execution_fails_explicitly():
    """Do not silently discard node metadata when tracing is requested."""
    with pytest.raises(NotImplementedError, match="node metadata tracing"):
        with preserve_node_meta():
            pass
