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

"""Threshold op performance test case"""
import time
import numpy as np
import pytest
import torch
import torch.nn.functional as F
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark

np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def threshold_forward_perf(input_tensor, threshold=0.5, value=0.0):
    """Get MindSpore threshold forward performance."""
    for _ in range(1000):
        _ = mint.nn.functional.threshold(input_tensor, threshold=threshold, value=value)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = mint.nn.functional.threshold(input_tensor, threshold=threshold, value=value)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore Threshold e2e time: {(end - start):.6f}s")
    return end - start


def generate_expect_forward_perf(input_tensor, threshold=0.5, value=0.0):
    """Get PyTorch threshold forward performance."""
    print(f"================shape: {input_tensor.shape}")

    for _ in range(1000):
        _ = F.threshold(input_tensor, threshold=threshold, value=value)

    start = time.time()
    for _ in range(1000):
        _ = F.threshold(input_tensor, threshold=threshold, value=value)
    end = time.time()

    print(f"PyTorch Threshold e2e time: {end - start:.6f}s")
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_perf_threshold_small():
    """
    Feature: Threshold forward performance with small tensors.
    Description: Benchmark threshold with small tensor (4x4).
    Expectation: Log performance metrics for analysis.
    """
    ms.set_device("CPU")
    shape = (4, 4)

    input_np = generate_random_input(shape, np.float32)

    ms_perf = threshold_forward_perf(ms.Tensor(input_np), 0.5, 0.0)
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), 0.5, 0.0)

    ratio = (ms_perf - BACKGROUND_NOISE) / expect_perf
    print(f"Performance ratio (MS/PyTorch): {ratio:.2f}x")
    print(f"MindSpore is {ratio:.2f}x slower than PyTorch")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_perf_threshold_medium():
    """
    Feature: Threshold forward performance with medium tensors.
    Description: Benchmark threshold with medium tensor (32x32).
    Expectation: Log performance metrics for analysis.
    """
    ms.set_device("CPU")
    shape = (32, 32)

    input_np = generate_random_input(shape, np.float32)

    ms_perf = threshold_forward_perf(ms.Tensor(input_np), 0.5, 0.0)
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), 0.5, 0.0)

    ratio = (ms_perf - BACKGROUND_NOISE) / expect_perf
    print(f"Performance ratio (MS/PyTorch): {ratio:.2f}x")
    print(f"MindSpore is {ratio:.2f}x slower than PyTorch")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_perf_threshold_large():
    """
    Feature: Threshold forward performance with large tensors.
    Description: Benchmark threshold with large tensor (128x128).
    Expectation: Log performance metrics for analysis.
    """
    ms.set_device("CPU")
    shape = (128, 128)

    input_np = generate_random_input(shape, np.float32)

    ms_perf = threshold_forward_perf(ms.Tensor(input_np), 0.5, 0.0)
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), 0.5, 0.0)

    ratio = (ms_perf - BACKGROUND_NOISE) / expect_perf
    print(f"Performance ratio (MS/PyTorch): {ratio:.2f}x")
    print(f"MindSpore is {ratio:.2f}x slower than PyTorch")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('threshold', [0.0, 0.5, 1.0, -0.5])
def test_perf_threshold_different_threshold(threshold):
    """
    Feature: Threshold forward performance with different threshold values.
    Description: Benchmark threshold with various threshold parameters.
    Expectation: Log performance metrics for analysis.
    """
    ms.set_device("CPU")
    shape = (32, 32)

    input_np = generate_random_input(shape, np.float32)

    ms_perf = threshold_forward_perf(ms.Tensor(input_np), threshold, 0.0)
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), threshold, 0.0)

    ratio = (ms_perf - BACKGROUND_NOISE) / expect_perf
    print(f"Performance ratio (threshold={threshold}): {ratio:.2f}x")
    print(f"MindSpore is {ratio:.2f}x slower than PyTorch")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('value', [0.0, 1.0, -1.0, 0.5])
def test_perf_threshold_different_value(value):
    """
    Feature: Threshold forward performance with different value parameters.
    Description: Benchmark threshold with various replacement values.
    Expectation: Log performance metrics for analysis.
    """
    ms.set_device("CPU")
    shape = (32, 32)

    input_np = generate_random_input(shape, np.float32)

    ms_perf = threshold_forward_perf(ms.Tensor(input_np), 0.5, value)
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), 0.5, value)

    ratio = (ms_perf - BACKGROUND_NOISE) / expect_perf
    print(f"Performance ratio (value={value}): {ratio:.2f}x")
    print(f"MindSpore is {ratio:.2f}x slower than PyTorch")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('dtype', [np.float32])
def test_perf_threshold_different_dtypes(dtype):
    """
    Feature: Threshold forward performance with different dtypes.
    Description: Benchmark threshold with float32.
    Expectation: Log performance metrics for analysis.
    """
    ms.set_device("CPU")
    shape = (32, 32)

    input_np = generate_random_input(shape, dtype)

    ms_perf = threshold_forward_perf(ms.Tensor(input_np), 0.5, 0.0)
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np.astype(np.float32)), 0.5, 0.0)

    ratio = (ms_perf - BACKGROUND_NOISE) / expect_perf
    print(f"Performance ratio (dtype={dtype.__name__}): {ratio:.2f}x")
    print(f"MindSpore is {ratio:.2f}x slower than PyTorch")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_perf_threshold_3d():
    """
    Feature: Threshold forward performance with 3D tensors.
    Description: Benchmark threshold with 3D tensor (16x32x32).
    Expectation: Log performance metrics for analysis.
    """
    ms.set_device("CPU")
    shape = (16, 32, 32)

    input_np = generate_random_input(shape, np.float32)

    ms_perf = threshold_forward_perf(ms.Tensor(input_np), 0.5, 0.0)
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), 0.5, 0.0)

    ratio = (ms_perf - BACKGROUND_NOISE) / expect_perf
    print(f"Performance ratio (3D tensor): {ratio:.2f}x")
    print(f"MindSpore is {ratio:.2f}x slower than PyTorch")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_perf_threshold_4d():
    """
    Feature: Threshold forward performance with 4D tensors.
    Description: Benchmark threshold with 4D tensor (8x3x32x32).
    Expectation: Log performance metrics for analysis.
    """
    ms.set_device("CPU")
    shape = (8, 3, 32, 32)

    input_np = generate_random_input(shape, np.float32)

    ms_perf = threshold_forward_perf(ms.Tensor(input_np), 0.5, 0.0)
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), 0.5, 0.0)

    ratio = (ms_perf - BACKGROUND_NOISE) / expect_perf
    print(f"Performance ratio (4D tensor): {ratio:.2f}x")
    print(f"MindSpore is {ratio:.2f}x slower than PyTorch")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_perf_threshold_very_large():
    """
    Feature: Threshold forward performance with very large tensors.
    Description: Benchmark threshold with very large tensor (256x256).
    Expectation: Log performance metrics for analysis.
    """
    ms.set_device("CPU")
    shape = (256, 256)

    input_np = generate_random_input(shape, np.float32)

    ms_perf = threshold_forward_perf(ms.Tensor(input_np), 0.5, 0.0)
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), 0.5, 0.0)

    ratio = (ms_perf - BACKGROUND_NOISE) / expect_perf
    print(f"Performance ratio (very large): {ratio:.2f}x")
    print(f"MindSpore is {ratio:.2f}x slower than PyTorch")


if __name__ == '__main__':
    test_perf_threshold_small()
    test_perf_threshold_medium()
    test_perf_threshold_large()
    test_perf_threshold_different_threshold(0.5)
    test_perf_threshold_different_value(0.0)
    test_perf_threshold_different_dtypes(np.float32)
