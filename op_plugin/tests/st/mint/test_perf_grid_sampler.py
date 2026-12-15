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
"""grid_sampler op performance test case"""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
import torch
import numpy as np
import pytest

from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    """Generate random input data for testing"""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_random_grid(shape, dtype):
    """Generate random grid data (normalized coordinates in [-1, 1])"""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def grid_sampler_forward_perf(input_tensor, grid):
    """get ms op forward performance"""
    op = mint.nn.functional.grid_sample
    print("================shape: ", input_tensor.shape)

    for _ in range(1000):
        output = op(input_tensor, grid)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(input_tensor, grid)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input_tensor, grid):
    """get torch op forward performance"""
    op = torch.nn.functional.grid_sample
    print("================shape: ", input_tensor.shape)

    for _ in range(1000):
        output = op(input_tensor, grid)

    start = time.time()
    for _ in range(1000):
        output = op(input_tensor, grid)
    end = time.time()

    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_grid_sampler_2d_perf(mode):
    """
    Feature: standard forward performance for 2D grid_sample.
    Description: test grid_sample op performance with 2D input.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    # Large 2D input for performance testing
    input_shape = (4, 64, 128, 128)
    grid_shape = (4, 64, 64, 2)

    input_data = generate_random_input(input_shape, np.float32)
    grid_data = generate_random_grid(grid_shape, np.float32)

    ms_perf = grid_sampler_forward_perf(
        ms.Tensor(input_data), ms.Tensor(grid_data))
    expect_perf = generate_expect_forward_perf(
        torch.Tensor(input_data), torch.Tensor(grid_data))

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_grid_sampler_3d_perf(mode):
    """
    Feature: standard forward performance for 3D grid_sample.
    Description: test grid_sample op performance with 3D input.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    # Large 3D input for performance testing
    input_shape = (2, 32, 32, 32, 32)
    grid_shape = (2, 16, 16, 16, 3)

    input_data = generate_random_input(input_shape, np.float32)
    grid_data = generate_random_grid(grid_shape, np.float32)

    ms_perf = grid_sampler_forward_perf(
        ms.Tensor(input_data), ms.Tensor(grid_data))
    expect_perf = generate_expect_forward_perf(
        torch.Tensor(input_data), torch.Tensor(grid_data))

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
