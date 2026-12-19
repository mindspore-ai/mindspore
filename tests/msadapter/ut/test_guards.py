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
"""Test the optional torch._guards import boundary used by AttnRes setup."""

import pytest

import mindspore.msadapter  # noqa: F401
from tests.mark_utils import arg_mark
from torch._guards import TracingContext, active_fake_mode, detect_fake_mode, tracing


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_guards_import_and_outside_trace_contract():
    """Expose guard names while reporting that eager code has no active trace."""
    assert TracingContext.try_get() is None
    assert active_fake_mode() is None
    assert detect_fake_mode((object(),)) is None
    with pytest.raises(RuntimeError, match="ongoing trace"):
        TracingContext.get()


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_guards_reject_unsupported_context_execution():
    """Fail explicitly instead of silently executing fake-tensor tracing."""
    with pytest.raises(NotImplementedError, match="fake-tensor tracing"):
        TracingContext(None)
    with pytest.raises(NotImplementedError, match="fake-tensor tracing"):
        with tracing(object()):
            pass


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_tracing_none_restores_thread_local_state():
    """Keep the no-trace state stable across a compatibility context."""
    with tracing(None):
        assert TracingContext.try_get() is None
        assert active_fake_mode() is None
    assert TracingContext.try_get() is None
