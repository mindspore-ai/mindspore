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
""" exp2 op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import torch
import numpy as np
import pytest
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    """
    Generate random numpy array with specified shape and data type
    Args:
        shape (tuple): Input tensor shape
        dtype (np.dtype): Data type of generated array
    Returns:
        np.ndarray: Random array with normal distribution
    """
    return np.random.randn(*shape).astype(dtype)


def exp2_forward_perf(input_tensor):
    """
    Test forward performance of MindSpore exp2 operator
    Args:
        input_tensor (ms.Tensor): Input tensor for exp2 op
    Returns:
        float: Average time cost of 1000 times forward execution
    """
    op = mint.exp2
    print("================shape: ", input_tensor.shape)

    # Warm up to eliminate initialization overhead
    for _ in range(1000):
        output = op(input_tensor)

    _pynative_executor.sync()
    start = time.time()
    # Formal performance test loop
    for _ in range(1000):
        output = op(input_tensor)
    _pynative_executor.sync()
    end = time.time()

    cost_time = end - start
    print(f"MindSpore {op} e2e time: ", cost_time)
    return cost_time


def generate_expect_forward_perf(input_tensor):
    """
    Test forward performance of PyTorch exp2 operator (equivalent: 2^input)
    Args:
        input_tensor (torch.Tensor): Input tensor for exp2 op
    Returns:
        float: Average time cost of 1000 times forward execution
    """
    # PyTorch has no direct exp2 op, use pow(2, x) to implement equivalent function
    def exp2_op(x):
        return torch.pow(2, x)

    op = exp2_op
    print("================shape: ", input_tensor.shape)

    # Warm up to eliminate initialization overhead
    for _ in range(1000):
        output = op(input_tensor)

    start = time.time()
    # Formal performance test loop
    for _ in range(1000):
        output = op(input_tensor)
    end = time.time()

    cost_time = end - start
    print("Torch exp2 (pow(2, x)) e2e time: ", cost_time)
    return cost_time


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_exp2_perf(mode):
    """
    Feature: exp2 operator forward performance test
    Description: Compare MindSpore mint.exp2 with PyTorch equivalent implementation performance
    Expectation: MindSpore exp2 performance should not be worse than 1.5x of PyTorch (minus background noise)
    """
    # Test shape: same multi-dimensional shape as cat op test for consistency
    shape = (10, 10, 10, 10, 10, 10)
    # Generate float32 random input (consistent with cat test)
    input_np = generate_random_input(shape, np.float32)

    # Test MindSpore exp2 performance
    ms_input = ms.Tensor(input_np)
    ms_perf = exp2_forward_perf(ms_input)

    # Test PyTorch equivalent exp2 performance
    torch_input = torch.Tensor(input_np)
    expect_perf = generate_expect_forward_perf(torch_input)

    # Performance assertion: MindSpore time (minus background noise) should be less than 1.1x PyTorch time
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
