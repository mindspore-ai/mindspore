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
"""Pipeline helper imports must not require the graph export stack."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import mindspore.msadapter
from msadapter.distributed import pipelining
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_pipeline_backward_helpers():
    """
    Feature: Independent pipeline backward helpers.
    Description: Import the functions used during distributed teardown through the proxy.
    Expectation: The real functions are available without requiring graph export.
    """
    from torch.distributed.pipelining._backward import stage_backward_input, stage_backward_weight

    assert callable(stage_backward_input)
    assert callable(stage_backward_weight)
    assert mindspore.msadapter.distributed.pipelining is pipelining


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
@pytest.mark.parametrize("name, module", [
    ("Pipe", "._IR"), ("pipe_split", "._IR"), ("SplitPoint", "._IR"), ("pipeline", "._IR"),
    ("PipelineStage", ".stage"), ("build_stage", ".stage"), ("Schedule1F1B", ".schedules"),
    ("ScheduleGPipe", ".schedules"), ("ScheduleInterleaved1F1B", ".schedules"),
    ("ScheduleLoopedBFS", ".schedules"), ("ScheduleInterleavedZeroBubble", ".schedules"),
    ("_ScheduleForwardOnly", ".schedules"),
])
def test_pipeline_lazy_exports(name, module):
    """
    Feature: Package exports.
    Description: Access public and private exports twice with an isolated loader.
    Expectation: The original namespace is discoverable and each name is resolved once.
    """
    value = object()
    provider = SimpleNamespace(**{name: value})
    with patch.dict(vars(pipelining)), patch.object(pipelining, "import_module", return_value=provider) as loader:
        vars(pipelining).pop(name, None)
        assert name in dir(pipelining)
        assert (name in pipelining.__all__) == (not name.startswith("_"))
        assert getattr(pipelining, name) is value
        assert getattr(pipelining, name) is value
        loader.assert_called_once_with(module, pipelining.__name__)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_pipeline_lazy_errors():
    """
    Feature: Optional dependency failures.
    Description: Look up an unknown name and request an export with a missing dependency.
    Expectation: Unknown names do not trigger imports and dependency errors remain visible.
    """
    with patch.dict(vars(pipelining)), patch.object(pipelining, "import_module") as loader:
        vars(pipelining).pop("Pipe", None)
        with pytest.raises(AttributeError, match="unknown_feature"):
            getattr(pipelining, "unknown_feature")
        loader.assert_not_called()
        loader.side_effect = ModuleNotFoundError("missing export dependency")
        with pytest.raises(ModuleNotFoundError, match="missing export dependency"):
            getattr(pipelining, "Pipe")
        assert "Pipe" not in vars(pipelining)
