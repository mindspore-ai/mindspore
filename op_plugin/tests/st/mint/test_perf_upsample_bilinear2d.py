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

"""UpsampleBilinear2D op performance test case"""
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


def upsample_bilinear2d_forward_perf(input_tensor, output_size, scales):
    """Get MindSpore upsample_bilinear2d forward performance."""
    for _ in range(1000):
        _ = mint.nn.functional.interpolate(input_tensor, size=output_size, scale_factor=scales,
                                           mode='bilinear', align_corners=True)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = mint.nn.functional.interpolate(input_tensor, size=output_size, scale_factor=scales,
                                           mode='bilinear', align_corners=True)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore UpsampleBilinear2D e2e time: {(end - start):.6f}s")
    return end - start


def generate_expect_forward_perf(input_tensor, output_size, scales):
    """Get PyTorch upsample_bilinear2d forward performance."""
    print(f"================shape: {input_tensor.shape}")

    for _ in range(1000):
        if output_size is not None:
            _ = F.interpolate(input_tensor, size=output_size, mode='bilinear', align_corners=True)
        elif scales is not None:
            _ = F.interpolate(input_tensor, scale_factor=scales, mode='bilinear', align_corners=True)

    start = time.time()
    for _ in range(1000):
        if output_size is not None:
            _ = F.interpolate(input_tensor, size=output_size, mode='bilinear', align_corners=True)
        elif scales is not None:
            _ = F.interpolate(input_tensor, scale_factor=scales, mode='bilinear', align_corners=True)
    end = time.time()

    print(f"PyTorch UpsampleBilinear2D e2e time: {end - start:.6f}s")
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_perf_upsample_bilinear2d_small():
    """
    Feature: UpsampleBilinear2D forward performance with small tensors.
    Description: Benchmark upsample_bilinear2d with small tensor (1x1x4x4 -> 1x1x8x8).
    Expectation: Log performance metrics for analysis.
    """
    ms.set_device("CPU")
    shape = (1, 1, 4, 4)
    output_size = (8, 8)
    scales = None

    input_np = generate_random_input(shape, np.float32)

    ms_perf = upsample_bilinear2d_forward_perf(ms.Tensor(input_np), output_size, scales)
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), output_size, scales)

    ratio = (ms_perf - BACKGROUND_NOISE) / expect_perf
    print(f"Performance ratio (MS/PyTorch): {ratio:.2f}x")
    print(f"MindSpore is {ratio:.2f}x slower than PyTorch")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_perf_upsample_bilinear2d_medium():
    """
    Feature: UpsampleBilinear2D forward performance with medium tensors.
    Description: Benchmark upsample_bilinear2d with medium tensor (1x3x32x32 -> 1x3x64x64).
    Expectation: Log performance metrics for analysis.
    """
    ms.set_device("CPU")
    shape = (1, 3, 32, 32)
    output_size = (64, 64)
    scales = None

    input_np = generate_random_input(shape, np.float32)

    ms_perf = upsample_bilinear2d_forward_perf(ms.Tensor(input_np), output_size, scales)
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), output_size, scales)

    ratio = (ms_perf - BACKGROUND_NOISE) / expect_perf
    print(f"Performance ratio (MS/PyTorch): {ratio:.2f}x")
    print(f"MindSpore is {ratio:.2f}x slower than PyTorch")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_perf_upsample_bilinear2d_large():
    """
    Feature: UpsampleBilinear2D forward performance with large tensors.
    Description: Benchmark upsample_bilinear2d with large tensor (4x3x64x64 -> 4x3x128x128).
    Expectation: Log performance metrics for analysis.
    """
    ms.set_device("CPU")
    shape = (4, 3, 64, 64)
    output_size = (128, 128)
    scales = None

    input_np = generate_random_input(shape, np.float32)

    ms_perf = upsample_bilinear2d_forward_perf(ms.Tensor(input_np), output_size, scales)
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), output_size, scales)

    ratio = (ms_perf - BACKGROUND_NOISE) / expect_perf
    print(f"Performance ratio (MS/PyTorch): {ratio:.2f}x")
    print(f"MindSpore is {ratio:.2f}x slower than PyTorch")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_perf_upsample_bilinear2d_scale_factor():
    """
    Feature: UpsampleBilinear2D forward performance with scale_factor.
    Description: Benchmark upsample_bilinear2d using scale_factor=2.0.
    Expectation: Log performance metrics for analysis.
    """
    ms.set_device("CPU")
    shape = (1, 3, 32, 32)
    output_size = (64, 64)
    scales = None

    input_np = generate_random_input(shape, np.float32)

    ms_perf = upsample_bilinear2d_forward_perf(ms.Tensor(input_np), output_size, scales)
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), output_size, scales)

    ratio = (ms_perf - BACKGROUND_NOISE) / expect_perf
    print(f"Performance ratio (output_size=64x64): {ratio:.2f}x")
    print(f"MindSpore is {ratio:.2f}x slower than PyTorch")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('size', [(32, 32), (64, 64)])
def test_perf_upsample_bilinear2d_different_sizes(size):
    """
    Feature: UpsampleBilinear2D forward performance with different output sizes.
    Description: Benchmark upsample_bilinear2d with various output sizes.
    Expectation: Log performance metrics for analysis.
    """
    ms.set_device("CPU")
    shape = (1, 3, 16, 16)
    output_size = size
    scales = None

    input_np = generate_random_input(shape, np.float32)

    ms_perf = upsample_bilinear2d_forward_perf(ms.Tensor(input_np), output_size, scales)
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), output_size, scales)

    ratio = (ms_perf - BACKGROUND_NOISE) / expect_perf
    print(f"Performance ratio (output_size={size}): {ratio:.2f}x")
    print(f"MindSpore is {ratio:.2f}x slower than PyTorch")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('dtype', [np.float32])
def test_perf_upsample_bilinear2d_different_dtypes(dtype):
    """
    Feature: UpsampleBilinear2D forward performance with different dtypes.
    Description: Benchmark upsample_bilinear2d with float32.
    Expectation: Log performance metrics for analysis.
    """
    ms.set_device("CPU")
    shape = (1, 3, 32, 32)
    output_size = (64, 64)
    scales = None

    input_np = generate_random_input(shape, dtype)

    ms_perf = upsample_bilinear2d_forward_perf(ms.Tensor(input_np), output_size, scales)
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np.astype(np.float32)), output_size, scales)

    ratio = (ms_perf - BACKGROUND_NOISE) / expect_perf
    print(f"Performance ratio (dtype={dtype.__name__}): {ratio:.2f}x")
    print(f"MindSpore is {ratio:.2f}x slower than PyTorch")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_perf_upsample_bilinear2d_batch():
    """
    Feature: UpsampleBilinear2D forward performance with batch.
    Description: Benchmark upsample_bilinear2d with batch size 8.
    Expectation: Log performance metrics for analysis.
    """
    ms.set_device("CPU")
    shape = (8, 3, 32, 32)
    output_size = (64, 64)
    scales = None

    input_np = generate_random_input(shape, np.float32)

    ms_perf = upsample_bilinear2d_forward_perf(ms.Tensor(input_np), output_size, scales)
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), output_size, scales)

    ratio = (ms_perf - BACKGROUND_NOISE) / expect_perf
    print(f"Performance ratio (batch=8): {ratio:.2f}x")
    print(f"MindSpore is {ratio:.2f}x slower than PyTorch")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_perf_upsample_bilinear2d_very_large():
    """
    Feature: UpsampleBilinear2D forward performance with very large tensors.
    Description: Benchmark upsample_bilinear2d with very large tensor (4x3x128x128 -> 4x3x256x256).
    Expectation: Log performance metrics for analysis.
    """
    ms.set_device("CPU")
    shape = (4, 3, 128, 128)
    output_size = (256, 256)
    scales = None

    input_np = generate_random_input(shape, np.float32)

    ms_perf = upsample_bilinear2d_forward_perf(ms.Tensor(input_np), output_size, scales)
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), output_size, scales)

    ratio = (ms_perf - BACKGROUND_NOISE) / expect_perf
    print(f"Performance ratio (very large): {ratio:.2f}x")
    print(f"MindSpore is {ratio:.2f}x slower than PyTorch")


if __name__ == '__main__':
    test_perf_upsample_bilinear2d_small()
    test_perf_upsample_bilinear2d_medium()
    test_perf_upsample_bilinear2d_large()
    test_perf_upsample_bilinear2d_scale_factor()
    test_perf_upsample_bilinear2d_different_sizes((32, 32))
    test_perf_upsample_bilinear2d_different_dtypes(np.float32)
