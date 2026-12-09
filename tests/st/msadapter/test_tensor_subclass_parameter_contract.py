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
"""Ascend regression for subclass Parameter construction and gradient updates."""

# This regression checks native device/version state and exact subclass preservation.
# pylint: disable=protected-access,unidiomatic-typecheck
import numpy as np

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.01)
def test_subclass_parameter_gradient_and_update():
    """
    Feature: Native subclass Parameter on Ascend.
    Description: Register an Ascend-resident subclass, accumulate two gradients and apply a gradient-descent step.
    Expectation: The custom type survives, gradients are independent, and the source shares only data updates.
    """
    ms.set_device('Ascend')

    class TaggedTensor(msa.Tensor):
        def __new__(cls, data, require_grad=True):
            result = msa.Tensor._make_subclass(cls, data, require_grad)
            result.tag = 'local-shard'
            return result

        def detach(self):
            return TaggedTensor(self, False)

    local = msa.arange(2, 4, dtype=msa.float32)
    assert str(local._ms_device).startswith('Ascend:')
    source = TaggedTensor(local)
    parameter = msa.nn.Parameter(source)
    module = msa.nn.Module()
    module.register_parameter('weight', parameter)
    assert dict(module.named_parameters())['weight'] is parameter
    assert source.data_ptr() == parameter.data_ptr()
    version = source._version
    for _ in range(2):
        (parameter * 2).sum().backward()
    assert type(parameter) is TaggedTensor and parameter.tag == 'local-shard'
    assert source.grad is None and source.requires_grad
    np.testing.assert_array_equal(parameter.grad.asnumpy(), [4.0, 4.0])
    with msa.no_grad():
        parameter.add_(parameter.grad, alpha=-0.25)
    np.testing.assert_array_equal(parameter.asnumpy(), [1.0, 2.0])
    np.testing.assert_array_equal(source.asnumpy(), [1.0, 2.0])
    assert parameter._version == source._version > version
