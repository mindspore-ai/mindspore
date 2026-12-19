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
"""Test import compatibility and the unsupported execution boundary."""

import inspect

import pytest

import mindspore.msadapter  # noqa: F401
import torch
from msadapter.fx.passes.fake_tensor_prop import FakeTensorProp as AdapterFakeTensorProp
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_fake_tensor_prop_import_and_execution_boundary():
    """
    Feature: Optional FX fake-tensor pass import.
    Description: Resolve the API through the Torch proxy and reject execution.
    Expectation: Import succeeds and unsupported fake execution fails explicitly.
    """
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    assert FakeTensorProp is AdapterFakeTensorProp
    assert str(inspect.signature(FakeTensorProp)) == "(module, mode=None)"

    executions = []

    class GraphModule:
        """Record calls if an unsupported implementation executes unexpectedly."""

        def __call__(self, *args):
            executions.append(args)

    for module, mode in ((GraphModule(), None), (object(), object()), (None, None)):
        with pytest.raises(NotImplementedError, match="fake-tensor propagation"):
            FakeTensorProp(module, mode)

    assert executions == []
    with pytest.raises(TypeError):
        FakeTensorProp()  # pylint: disable=no-value-for-parameter

    assert torch.fx.passes.fake_tensor_prop.FakeTensorProp is FakeTensorProp
