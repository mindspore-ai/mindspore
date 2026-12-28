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
"""Test optional FX experimental import boundaries used by AttnRes setup."""

import inspect

import pytest

# Install MSAdapter's Torch proxy before importing redirected modules.
# pylint: disable=wrong-import-order
from mindspore import msadapter
from tests.mark_utils import arg_mark
from torch.fx.experimental.proxy_tensor import get_proxy_mode, make_fx
from torch.fx.experimental.symbolic_shapes import (
    DimDynamic,
    ShapeEnv,
    StatelessSymbolicContext,
)
# pylint: enable=wrong-import-order


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_fx_experimental_imports_match_attnres_names():
    """Expose the names imported by HyperParallel's graph tracer."""
    assert msadapter.__name__.endswith("msadapter")
    parameters = inspect.signature(make_fx).parameters
    assert "record_stack_traces" in parameters
    assert "record_module_stack" in parameters
    assert DimDynamic.DYNAMIC.value == 0
    assert DimDynamic.STATIC.value == 2


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_fx_experimental_execution_fails_explicitly():
    """Reject graph and symbolic-shape execution without fake metadata."""
    with pytest.raises(NotImplementedError, match="proxy-tensor tracing"):
        make_fx(lambda value: value)
    with pytest.raises(NotImplementedError, match="symbolic-shape tracing"):
        ShapeEnv()
    with pytest.raises(NotImplementedError, match="symbolic-shape tracing"):
        StatelessSymbolicContext(dynamic_sizes=[DimDynamic.STATIC])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_get_proxy_mode_reports_no_tracing_mode():
    """Keep eager callers on the non-tracing path and reject positional arguments."""
    from msadapter.fx.experimental import proxy_tensor as msa_proxy_tensor

    assert get_proxy_mode is msa_proxy_tensor.get_proxy_mode
    assert get_proxy_mode() is None
    with pytest.raises(TypeError):
        get_proxy_mode("unexpected")
