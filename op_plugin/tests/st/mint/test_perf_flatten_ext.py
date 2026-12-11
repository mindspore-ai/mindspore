# Copyright 2024 Huawei Technologies Co., Ltd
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
""" flatten_ext op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE



def generate_random_input(shape, dtype):
    """
    Generate random numpy array with specified shape and dtype
    Args:
        shape (tuple): Input tensor shape
        dtype (np.dtype): Data type of generated array
    Returns:
        np.ndarray: Random array filled with normal distribution values
    """
    return np.random.randn(*shape).astype(dtype)


def flatten_ext_forward_perf(input_tensor, start_dim=1, end_dim=-1):
    """
    Get MindSpore flatten_ext op forward performance
    Args:
        input_tensor (ms.Tensor): Input tensor for flatten_ext op
        start_dim (int): Start dimension for flattening, default is 1
        end_dim (int): End dimension for flattening, default is -1
    Returns:
        float: Average forward time of 1000 iterations
    """
    op = mint.flatten
    print(f"================shape: {input_tensor.shape}, start_dim: {start_dim}, end_dim: {end_dim}")

    # Warm up: run 1000 times to eliminate initialization overhead
    for _ in range(1000):
        output = op(input_tensor, start_dim, end_dim)

    _pynative_executor.sync()  # Synchronize to ensure accurate time measurement
    start = time.time()
    # Formal performance test: run 1000 times
    for _ in range(1000):
        output = op(input_tensor, start_dim, end_dim)
    _pynative_executor.sync()
    end = time.time()

    elapsed_time = end - start
    print(f"MindSpore {op} e2e time: {elapsed_time}")
    return elapsed_time


def generate_expect_forward_perf(input_tensor, start_dim=1, end_dim=-1):
    """
    Get PyTorch flatten (equivalent to flatten_ext) forward performance
    Args:
        input_tensor (torch.Tensor): Input tensor for flatten op
        start_dim (int): Start dimension for flattening, default is 1
        end_dim (int): End dimension for flattening, default is -1
    Returns:
        float: Average forward time of 1000 iterations
    """
    # torch.flatten is equivalent to mindspore's flatten_ext
    op = torch.flatten
    print(f"================shape: {input_tensor.shape}, start_dim: {start_dim}, end_dim: {end_dim}")

    # Warm up: run 1000 times to eliminate initialization overhead
    for _ in range(1000):
        output = op(input_tensor, start_dim, end_dim)

    start = time.time()
    # Formal performance test: run 1000 times
    for _ in range(1000):
        output = op(input_tensor, start_dim, end_dim)
    end = time.time()

    elapsed_time = end - start
    print(f"Torch {op} e2e time: {elapsed_time}")
    return elapsed_time


@arg_mark(plat_marks=['cpu_linux'], level_mark='level2', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('start_dim, end_dim', [(1, -1), (2, 4), (0, -1)])  # Test different dimension combinations
def test_flatten_ext_perf(mode, start_dim, end_dim):
    """
    Feature: flatten_ext op standard forward performance.
    Description: test flatten_ext op performance with different dimension parameters.
    Expectation: MindSpore flatten_ext performance is within 1.5x of PyTorch flatten performance.
    """
    # Define test input shape (high-dimensional tensor to highlight flatten performance difference)
    test_shape = (8, 16, 32, 64, 16)
    # Generate random float32 input data
    input_np = generate_random_input(test_shape, np.float32)

    # Convert to MindSpore tensor and test performance
    ms_input = ms.Tensor(input_np)
    ms_perf = flatten_ext_forward_perf(ms_input, start_dim, end_dim)

    # Convert to PyTorch tensor and test performance (baseline)
    torch_input = torch.Tensor(input_np)
    expect_perf = generate_expect_forward_perf(torch_input, start_dim, end_dim)

    # Performance assertion: MindSpore time (minus background noise) should be less than 1.5x PyTorch time
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
