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
""" new_empty op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622, W0613
import time
import mindspore as ms
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import numpy as np
import pytest


def generate_random_input(size):
    """Generate test data."""
    return size


def new_empty_forward_perf(input_tensor, size):
    """Get MindSpore new_empty forward performance."""
    op = ms.Tensor.new_empty
    print("================shape: ", size)

    for _ in range(1000):
        output = op(input_tensor, size)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(input_tensor, size)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input_tensor, size):
    """Get PyTorch new_empty forward performance."""
    op = torch.Tensor.new_empty
    print("================shape: ", size)

    for _ in range(1000):
        output = op(input_tensor, size)

    start = time.time()
    for _ in range(1000):
        output = op(input_tensor, size)
    end = time.time()

    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='unessential',
)
@pytest.mark.parametrize('mode', ['pynative'])
def test_new_empty_perf_small(mode):
    """
    Feature: standard forward performance for small tensor.
    Description: test new_empty op performance with small tensor (10x10).
    Expectation: expect performance OK.
    """
    size = (10, 10)
    input_tensor = torch.ones((), dtype=torch.float32)
    ms_perf = new_empty_forward_perf(
        ms.Tensor(1.0, dtype=ms.float32), size)
    expect_perf = generate_expect_forward_perf(input_tensor, size)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='unessential',
)
@pytest.mark.parametrize('mode', ['pynative'])
def test_new_empty_perf_medium(mode):
    """
    Feature: standard forward performance for medium tensor.
    Description: test new_empty op performance with medium tensor (100x100).
    Expectation: expect performance OK.
    """
    size = (100, 100)
    input_tensor = torch.ones((), dtype=torch.float32)
    ms_perf = new_empty_forward_perf(
        ms.Tensor(1.0, dtype=ms.float32), size)
    expect_perf = generate_expect_forward_perf(input_tensor, size)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='unessential',
)
@pytest.mark.parametrize('mode', ['pynative'])
def test_new_empty_perf_large(mode):
    """
    Feature: standard forward performance for large tensor.
    Description: test new_empty op performance with large tensor (10x10x10x10).
    Expectation: expect performance OK.
    """
    size = (10, 10, 10, 10)
    input_tensor = torch.ones((), dtype=torch.float32)
    ms_perf = new_empty_forward_perf(
        ms.Tensor(1.0, dtype=ms.float32), size)
    expect_perf = generate_expect_forward_perf(input_tensor, size)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='unessential',
)
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('dtype', [
    (ms.float32, torch.float32),
    (ms.float64, torch.float64),
    (ms.int32, torch.int32),
])
def test_new_empty_perf_dtype(mode, dtype):
    """
    Feature: forward performance for different dtypes.
    Description: test new_empty op performance with different dtypes.
    Expectation: expect performance OK.
    """
    ms_dtype, torch_dtype = dtype
    size = (50, 50)
    input_tensor = torch.ones((), dtype=torch_dtype)
    ms_perf = new_empty_forward_perf(
        ms.Tensor(1.0, dtype=ms_dtype), size)
    expect_perf = generate_expect_forward_perf(input_tensor, size)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
