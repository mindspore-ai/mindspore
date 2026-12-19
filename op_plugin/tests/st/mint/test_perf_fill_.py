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
""" fill_ op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import mindspore as ms
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import numpy as np
import pytest


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.randn(*shape).astype(dtype)


def fill_scalar_forward_perf(input_data, value):
    """get ms op forward performance for fill_ with scalar"""
    input_tensor = ms.Tensor(input_data)
    # Warm-up
    for _ in range(1000):
        _ = input_tensor.fill_(value)

    _pynative_executor.sync()
    start = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_tensor.fill_(value)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def generate_expect_fill_scalar_forward_perf(input_data, value):
    """get torch op forward performance for fill_ with scalar"""
    op = torch.Tensor.fill_
    input_tensor = torch.Tensor(input_data)

    # Warm-up
    for _ in range(1000):
        _ = op(input_tensor, value)
    start = time.time()

    # Performance test
    for _ in range(1000):
        _ = op(input_tensor, value)
    end = time.time()

    return end - start


def fill_tensor_forward_perf(input_data, value_data):
    """get ms op forward performance for fill_ with tensor"""
    input_tensor = ms.Tensor(input_data)
    value_tensor = ms.Tensor(value_data)

    # Warm-up
    for _ in range(1000):
        _ = input_tensor.fill_(value_tensor)

    _pynative_executor.sync()
    start = time.time()

    # Performance test
    for _ in range(1000):
        _ = input_tensor.fill_(value_tensor)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def generate_expect_fill_tensor_forward_perf(input_data, value_data):
    """get torch op forward performance for fill_ with tensor"""
    op = torch.Tensor.fill_
    input_tensor = torch.Tensor(input_data)
    value_tensor = torch.Tensor(value_data)

    # Warm-up
    for _ in range(1000):
        _ = op(input_tensor, value_tensor)
    start = time.time()

    # Performance test
    for _ in range(1000):
        _ = op(input_tensor, value_tensor)
    end = time.time()

    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_fill_scalar_perf(mode):
    """
    Feature: standard forward performance for fill_ with scalar.
    Description: test fill_ op performance with scalar value.
    Expectation: expect performance OK.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input_data = generate_random_input(shape, np.float32)
    value = 5.0
    ms_perf = fill_scalar_forward_perf(input_data, value)
    expect_perf = generate_expect_fill_scalar_forward_perf(input_data, value)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_fill_tensor_perf(mode):
    """
    Feature: standard forward performance for fill_ with tensor.
    Description: test fill_ op performance with tensor value.
    Expectation: expect performance OK.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input_data = generate_random_input(shape, np.float32)
    # fill_ requires 0-dimension value tensor (scalar tensor)
    value_data = np.array(5.0, dtype=np.float32)
    ms_perf = fill_tensor_forward_perf(input_data, value_data)
    expect_perf = generate_expect_fill_tensor_forward_perf(
        input_data, value_data)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
