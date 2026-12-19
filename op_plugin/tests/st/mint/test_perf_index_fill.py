#!/usr/bin/env python3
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
""" index_fill performance test case """
import time
import numpy as np
import mindspore as ms
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-10, 10, shape).astype(dtype)


def index_fill_forward_perf(input_tensor, dim, index, value):
    """Get ms op forward performance."""
    for _ in range(1000):
        _ = input_tensor.index_fill(dim, index, value)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = input_tensor.index_fill(dim, index, value)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def generate_expect_forward_perf(input_tensor, dim, index, value):
    """Get torch op forward performance."""
    for _ in range(1000):
        _ = torch.index_fill(input_tensor, dim, index, value)

    start = time.time()
    for _ in range(1000):
        _ = torch.index_fill(input_tensor, dim, index, value)
    end = time.time()
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_perf_index_fill_basic():
    """
    Feature: performance test for basic scenario.
    Description: test index_fill performance with dim=0 index tensor.
    Expectation: performance meets requirements.
    """
    shape = (100, 200, 50)
    x = generate_random_input(shape, np.float32)
    dim = 0
    index = np.arange(0, 10, dtype=np.int64)
    value = -1.0

    ms_perf = index_fill_forward_perf(
        ms.Tensor(x), dim, ms.Tensor(index, dtype=ms.int32), value)
    expect_perf = generate_expect_forward_perf(
        torch.tensor(x), dim, torch.tensor(index, dtype=torch.int64), value)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_perf_index_fill_dim1():
    """
    Feature: performance test for dim=1 scenario.
    Description: test index_fill performance with dim=1 index tensor.
    Expectation: performance meets requirements.
    """
    shape = (50, 100, 200)
    x = generate_random_input(shape, np.float32)
    dim = 1
    index = np.arange(0, 20, dtype=np.int64)
    value = 999.0

    ms_perf = index_fill_forward_perf(
        ms.Tensor(x), dim, ms.Tensor(index, dtype=ms.int32), value)
    expect_perf = generate_expect_forward_perf(
        torch.tensor(x), dim, torch.tensor(index, dtype=torch.int64), value)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_perf_index_fill_large_index():
    """
    Feature: performance test for large index tensor.
    Description: test index_fill performance with many indices to fill.
    Expectation: performance meets requirements.
    """
    shape = (100, 500, 100)
    x = generate_random_input(shape, np.float32)
    dim = 1
    index = np.arange(0, 100, dtype=np.int64)
    value = 0.0

    ms_perf = index_fill_forward_perf(
        ms.Tensor(x), dim, ms.Tensor(index, dtype=ms.int32), value)
    expect_perf = generate_expect_forward_perf(
        torch.tensor(x), dim, torch.tensor(index, dtype=torch.int64), value)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_perf_index_fill_last_dim():
    """
    Feature: performance test for last dimension.
    Description: test index_fill performance filling along last dimension.
    Expectation: performance meets requirements.
    """
    shape = (64, 64, 64)
    x = generate_random_input(shape, np.float32)
    dim = 2
    index = np.array([0, 10, 20, 30, 40, 50, 60], dtype=np.int64)
    value = 3.14159

    ms_perf = index_fill_forward_perf(
        ms.Tensor(x), dim, ms.Tensor(index, dtype=ms.int32), value)
    expect_perf = generate_expect_forward_perf(
        torch.tensor(x), dim, torch.tensor(index, dtype=torch.int64), value)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_perf_index_fill_single_index():
    """
    Feature: performance test for single index.
    Description: test index_fill performance with single element index.
    Expectation: performance meets requirements.
    """
    shape = (1000, 1000)
    x = generate_random_input(shape, np.float32)
    dim = 0
    index = np.array([0], dtype=np.int64)
    value = -999.0

    ms_perf = index_fill_forward_perf(
        ms.Tensor(x), dim, ms.Tensor(index, dtype=ms.int32), value)
    expect_perf = generate_expect_forward_perf(
        torch.tensor(x), dim, torch.tensor(index, dtype=torch.int64), value)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
