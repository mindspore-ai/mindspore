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
""" div op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import random
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import numpy as np
import pytest


def generate_random_input(shape):
    """Generate test data."""
    return np.random.uniform(-1, 1, shape)


def generate_scalar_input():
    """Generate test data."""
    return random.random()


def div_forward_perf(input, other):
    """get ms op forward performance"""
    op = mint.div

    for _ in range(1000):
        output = op(input, other)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(input, other)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end-start))
    return  end-start


def generate_expect_forward_perf(input, other):
    """get torch op forward performance"""
    op = torch.div

    for _ in range(1000):
        output = op(input, other)

    start = time.time()
    for _ in range(1000):
        output = op(input, other)
    end = time.time()

    print(f"Torch {op} e2e time: ", end-start)
    return end-start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_div_perf(mode):
    """
    Feature: standard forward performance.
    Description: test div op performance.
    Expectation: expect performance OK.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input = generate_random_input(shape)
    other = generate_random_input(shape)
    ms_perf = div_forward_perf(ms.Tensor(input), ms.Tensor(other))
    expect_perf = generate_expect_forward_perf(torch.Tensor(input), torch.Tensor(other))
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 2.5).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_divs_perf(mode):
    """
    Feature: standard forward performance.
    Description: test div op performance.
    Expectation: expect performance OK.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input = generate_random_input(shape)
    other = generate_scalar_input()
    ms_perf = div_forward_perf(ms.Tensor(input), other)
    expect_perf = generate_expect_forward_perf(torch.Tensor(input), other)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 2.5).all()


def divmod_forward_perf(input, other, rounding_mode):
    """get ms op forward performance"""
    op = mint.div

    for _ in range(1000):
        output = op(input, other, rounding_mode=rounding_mode)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(input, other, rounding_mode=rounding_mode)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end-start))
    return  end-start


def generate_expect_divmod_forward_perf(input, other, rounding_mode):
    """get torch op forward performance"""
    op = torch.div

    for _ in range(1000):
        output = op(input, other, rounding_mode=rounding_mode)

    start = time.time()
    for _ in range(1000):
        output = op(input, other, rounding_mode=rounding_mode)
    end = time.time()

    print(f"Torch {op} e2e time: ", end-start)
    return end-start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_divmod_perf(mode):
    """
    Feature: standard forward performance.
    Description: test div op performance.
    Expectation: expect performance OK.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input = generate_random_input(shape)
    other = generate_random_input(shape)
    ms_perf = divmod_forward_perf(ms.Tensor(input), ms.Tensor(other), rounding_mode="floor")
    expect_perf = generate_expect_divmod_forward_perf(torch.Tensor(input), torch.Tensor(other), rounding_mode="floor")
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 2.5).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_divmods_perf(mode):
    """
    Feature: standard forward performance.
    Description: test div op performance.
    Expectation: expect performance OK.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input = generate_random_input(shape)
    other = generate_scalar_input()
    ms_perf = divmod_forward_perf(ms.Tensor(input), other, rounding_mode="floor")
    expect_perf = generate_expect_divmod_forward_perf(torch.Tensor(input), other, rounding_mode="floor")
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 2.5).all()
