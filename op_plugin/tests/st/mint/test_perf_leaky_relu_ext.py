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
""" leaky_relu_ext op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import mindspore as ms
from mindspore import ops
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import numpy as np
import pytest


def generate_random_input(shape, dtype):
    """Generate random input for performance testing."""
    return np.random.randn(*shape).astype(dtype)


def leaky_relu_ext_forward_perf(input_tensor: ms.Tensor, negative_slope=0.01):
    """Get MindSpore leaky_relu_ext forward performance."""

    print("================shape: ", input_tensor.shape)
    # Reduce warmup and test iterations to prevent timeout
    for _ in range(100):
        _ = ops.leaky_relu(input_tensor, negative_slope)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(100):
        _ = ops.leaky_relu(input_tensor, negative_slope)
    _pynative_executor.sync()
    end = time.time()
    print(f"MindSpore leaky_relu_ext({negative_slope}) e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input_tensor: torch.Tensor, negative_slope=0.01):
    """Get Torch leaky_relu forward performance (with negative_slope)."""

    print("================shape: ", tuple(input_tensor.shape))
    # Reduce warmup and test iterations to prevent timeout
    for _ in range(100):
        _ = torch.nn.functional.leaky_relu(input_tensor, negative_slope=negative_slope)
    start = time.time()
    for _ in range(100):
        _ = torch.nn.functional.leaky_relu(input_tensor, negative_slope=negative_slope)
    end = time.time()
    print(f"Torch leaky_relu({negative_slope}) e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_leaky_relu_ext_perf(mode):
    """
    Feature: leaky_relu_ext forward performance.
    Description: test leaky_relu_ext op performance between MindSpore and PyTorch.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Test with smaller tensor sizes to prevent timeout
    test_configs = [
        ((100, 100), 0.01),  # Smaller tensor with default slope
        ((100, 100), 0.1),   # Same size with different slope
        ((50, 50, 50), 0.01),  # 3D tensor
        ((20, 20, 20, 20), 0.01),  # 4D tensor
    ]

    for shape, negative_slope in test_configs:
        print(f"Testing shape: {shape}, negative_slope: {negative_slope}")

        # Generate input data
        input_np = generate_random_input(shape, np.float32)
        ms_tensor = ms.Tensor(input_np)
        torch_tensor = torch.tensor(input_np)

        # Measure performance
        ms_perf = leaky_relu_ext_forward_perf(ms_tensor, negative_slope)
        expect_perf = generate_expect_forward_perf(torch_tensor, negative_slope)

        # Check performance threshold
        msg = f"Performance exceeds PyTorch by more than 10% for shape {shape}, MS: {ms_perf}, Torch: {expect_perf}"
        assert ms_perf - BACKGROUND_NOISE <= expect_perf * 1.1, msg
