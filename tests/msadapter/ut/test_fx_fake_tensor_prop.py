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

# MSAdapter must install the Torch proxy before importing redirected modules.
# pylint: disable=wrong-import-order
from mindspore import msadapter
import torch
from msadapter.fx.passes.fake_tensor_prop import FakeTensorProp as AdapterFakeTensorProp
from tests.mark_utils import arg_mark
from torch.fx.passes import fake_tensor_prop as torch_fake_tensor_prop
# pylint: enable=wrong-import-order


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_fake_tensor_prop_import_and_execution_boundary():
    """
    Feature: Optional FX fake-tensor pass import.
    Description: Resolve the API through the Torch proxy and reject execution.
    Expectation: Import succeeds and unsupported fake execution fails explicitly.
    """
    fake_tensor_prop = torch_fake_tensor_prop.FakeTensorProp

    assert msadapter.__name__.endswith("msadapter")
    assert fake_tensor_prop is AdapterFakeTensorProp
    assert str(inspect.signature(fake_tensor_prop)) == "(module, mode=None)"

    executions = []

    class GraphModule:
        """Record calls if an unsupported implementation executes unexpectedly."""

        def __call__(self, *args):
            executions.append(args)

    for module, mode in ((GraphModule(), None), (object(), object()), (None, None)):
        with pytest.raises(NotImplementedError, match="fake-tensor propagation"):
            fake_tensor_prop(module, mode)

    assert not executions
    with pytest.raises(TypeError):
        fake_tensor_prop()  # pylint: disable=no-value-for-parameter

    assert torch.fx.passes.fake_tensor_prop.FakeTensorProp is fake_tensor_prop
