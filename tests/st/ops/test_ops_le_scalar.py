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
"""Regression tests for LeScalar."""

import numpy as np
import pytest

import mindspore as ms
from mindspore.ops.auto_generate import LeScalar
from tests.mark_utils import arg_mark
from tests.st.utils import test_utils


@test_utils.run_with_cell
def le_scalar_forward_func(x, other):
    return LeScalar()(x, other)


@test_utils.run_with_cell
def le_scalar_backward_func(x, other):
    return ms.grad(le_scalar_forward_func, 0)(x, other)


@arg_mark(plat_marks=['platform_ascend', 'platform_ascend910b'], level_mark='level1',
          card_mark='onecard', mem_peak=1024.0)
@pytest.mark.parametrize('context_mode, dtype, values, other, expected', [
    pytest.param(ms.GRAPH_MODE, ms.int32, [-2, -1, 0, 1], -0.5,
                 [True, True, False, False], id='graph-int32-fraction'),
    pytest.param(ms.PYNATIVE_MODE, ms.int64, [16777215, 16777216, 16777217], 16777216,
                 [True, True, False], id='pynative-int64-exact'),
])
def test_le_scalar_forward_boundaries(context_mode, dtype, values, other, expected):
    """
    Feature: LeScalar.
    Description: Compare integer tensors against fractional or large integer scalars.
    Expectation: Inclusive boolean results without scalar truncation or integer precision loss.
    """
    ms.set_context(mode=context_mode, jit_config={'jit_level': 'O0'})
    x = ms.Tensor(values, dtype=dtype)
    output = le_scalar_forward_func(x, other)
    assert output.dtype == ms.bool_
    assert output.shape == x.shape
    np.testing.assert_array_equal(output.asnumpy(), np.array(expected, dtype=np.bool_))


@arg_mark(plat_marks=['platform_ascend', 'platform_ascend910b'], level_mark='level1',
          card_mark='onecard', mem_peak=1024.0)
def test_le_scalar_dynamic_rank():
    """
    Feature: LeScalar dynamic inference.
    Description: Reuse one input signature across ranks, including rank zero.
    Expectation: Every invocation retains the input shape and returns inclusive boolean comparisons.
    """
    ms.set_context(mode=ms.GRAPH_MODE, jit_config={'jit_level': 'O0'})
    net = test_utils.to_cell_obj(le_scalar_forward_func)
    net.set_inputs(ms.Tensor(shape=None, dtype=ms.float32), 0.5)
    inputs = [np.array(0.5, dtype=np.float32),
              np.array([[[-1, 0.5, 2]], [[0.5, 1, 0]]], dtype=np.float32)]
    for values in inputs:
        output = net(ms.Tensor(values), 0.5)
        assert output.dtype == ms.bool_
        assert output.shape == values.shape
        np.testing.assert_array_equal(output.asnumpy(), np.less_equal(values, 0.5))


@arg_mark(plat_marks=['platform_ascend', 'platform_ascend910b'], level_mark='level1',
          card_mark='onecard', mem_peak=1024.0)
def test_le_scalar_backward_returns_zero():
    """
    Feature: LeScalar bprop registration.
    Description: Differentiate a scalar comparison on both sides of its equality boundary.
    Expectation: The input gradient exists and is zero everywhere, including at equality.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor([[-1, 0, 0.5], [1, 0.5, 2]], dtype=ms.float32)
    output = le_scalar_backward_func(x, 0.5)
    assert output.dtype == x.dtype
    assert output.shape == x.shape
    np.testing.assert_array_equal(output.asnumpy(), np.zeros((2, 3), dtype=np.float32))
