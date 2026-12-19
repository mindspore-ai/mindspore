# Copyright 2025 Huawei Technologies Co., Ltd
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
# pylint: disable=unused-variable
""" arange op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch

np.random.seed(42)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(start, end, step):
    """Generate test data."""
    return torch.arange(start, end, step)


def arange_forward_func(start, end, step):
    """MindSpore forward function wrapper."""
    return mint.arange(start, end, step)


def arange_backward_func(start, end, step):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(arange_forward_func, (0,))(start, end, step)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_arange_std(mode):
    """
    Feature: pyboost function.
    Description: test function arange.
    Expectation: expect correct result.
    """
    start = 100.5
    end = 10500.9
    step = 3.3
    expect = generate_expect_forward_output(start, end, step)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = arange_forward_func(start, end, step)
    else:
        output = jit(arange_forward_func, backend="ms_backend",
                     jit_level="O0")(start, end, step)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     rtol=0.0001, atol=0.0001, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('step', [1, 2, 5, 10, 0.5, 0.1])
def test_arange_different_steps(mode, step):
    """
    Feature: step parameter coverage for arange operator.
    Description: test arange with different step values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    start = 0
    end = 100
    expect = generate_expect_forward_output(start, end, step)

    if mode == 'pynative':
        output = arange_forward_func(start, end, step)
    else:
        output = jit(arange_forward_func, backend="ms_backend",
                     jit_level="O0")(start, end, step)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     rtol=0.0001, atol=0.0001, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('range_tuple', [
    (0, 10, 1),
    (-10, 10, 2),
    (5, 50, 3),
    (-100, -50, 5),
])
def test_arange_range_variations(mode, range_tuple):
    """
    Feature: range variations for arange operator.
    Description: test arange with different start/end/step combinations.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    start, end, step = range_tuple
    expect = generate_expect_forward_output(start, end, step)

    if mode == 'pynative':
        output = arange_forward_func(start, end, step)
    else:
        output = jit(arange_forward_func, backend="ms_backend",
                     jit_level="O0")(start, end, step)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     rtol=0.0001, atol=0.0001, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_arange_long_sequence(mode):
    """
    Feature: long sequence support for arange operator.
    Description: test arange with large output size.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    start = 0
    end = 10000
    step = 1
    expect = generate_expect_forward_output(start, end, step)

    if mode == 'pynative':
        output = arange_forward_func(start, end, step)
    else:
        output = jit(arange_forward_func, backend="ms_backend",
                     jit_level="O0")(start, end, step)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     rtol=0.0001, atol=0.0001, equal_nan=True)
