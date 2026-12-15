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
""" reverse_v2 op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import numpy as np
import pytest


def generate_random_input(shape, dtype):
    """Generate random test input data"""
    return np.random.randn(*shape).astype(dtype)


def reverse_v2_forward_perf(input_tensor, dims):
    """Test forward performance of MindSpore reverse_v2 operator"""
    op = mint.flip
    print(f"================shape: {input_tensor.shape}, dims: {dims}")

    # Warm-up: Execute 1000 times to eliminate initialization impact
    for _ in range(1000):
        output = op(input_tensor, dims)

    _pynative_executor.sync()
    start = time.time()
    # Formal timing: Execute 1000 times
    for _ in range(1000):
        output = op(input_tensor, dims)
    _pynative_executor.sync()
    end = time.time()

    cost_time = end - start
    print(f"MindSpore {op} e2e time: {cost_time}")
    return cost_time


def generate_expect_forward_perf(input_tensor, dims):
    """Test forward performance of PyTorch flip operator (corresponding to reverse_v2)"""
    # torch.flip is the equivalent operator of MindSpore reverse_v2 in PyTorch
    op = torch.flip
    print(f"================shape: {input_tensor.shape}, dims: {dims}")

    # Warm-up: Execute 1000 times to eliminate initialization impact
    for _ in range(1000):
        output = op(input_tensor, dims)

    start = time.time()
    # Formal timing: Execute 1000 times
    for _ in range(1000):
        output = op(input_tensor, dims)
    end = time.time()

    cost_time = end - start
    print(f"Torch {op} e2e time: {cost_time}")
    return cost_time


@arg_mark(plat_marks=['cpu_linux'], level_mark='level2', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_reverse_v2_perf(mode):
    """
    Feature: reverse_v2 forward performance.
    Description: Test reverse_v2 operator forward performance.
    Expectation: Expect performance to meet the standard.
    """
    # Define test input shape (consistent with original cat test dimensions)
    shape = (10, 10, 10, 10, 10, 10)
    # Define dimensions to reverse (adjust as needed, last 3 dimensions in example)
    dims = (-3, -2, -1)
    # Generate random input data
    input_np = generate_random_input(shape, np.float32)

    # MindSpore performance test
    ms_input = ms.Tensor(input_np)
    ms_perf = reverse_v2_forward_perf(ms_input, dims)

    # PyTorch performance test (as baseline)
    torch_input = torch.Tensor(input_np)
    expect_perf = generate_expect_forward_perf(torch_input, dims)

    # Performance assertion: MindSpore time cost (after deducting background noise)
    # should not exceed 1.1 times of PyTorch
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
