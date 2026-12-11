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

"""ReplicationPad3D performance test case"""
import time

import torch
from torch import nn
import numpy as np
import pytest
import mindspore as ms
from mindspore import mint
from tests.utils.mark_utils import arg_mark

np.random.seed(42)


def replication_pad_3d_ms(x, padding):
    """MindSpore replication_pad_3d forward."""
    return mint.nn.functional.pad(x, padding, mode='replicate')


def replication_pad_3d_torch(x, padding):
    """PyTorch replication_pad_3d forward."""
    pad_module = nn.ReplicationPad3d(padding)
    return pad_module(x)


def benchmark(func, x, padding, n_warmup=1000, n_runs=1000):
    """Benchmark a function."""
    for _ in range(n_warmup):
        func(x, padding)

    start = time.perf_counter()
    for _ in range(n_runs):
        func(x, padding)
    end = time.perf_counter()

    return (end - start) / n_runs * 1000


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_perf_replication_pad_3d_small():
    """
    Feature: Performance test for replication_pad_3d with small tensors.
    Description: Benchmark replication_pad_3d with small tensor (1x2x8x8x8).
    Expectation: MindSpore performance within 1.1x of PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (1, 2, 8, 8, 8)
    padding = (1, 1, 1, 1, 1, 1)

    x_ms = ms.Tensor(np.random.uniform(-1, 1, shape).astype(np.float32))
    x_torch = torch.tensor(np.random.uniform(-1, 1, shape).astype(np.float32))

    ms_time = benchmark(replication_pad_3d_ms, x_ms, padding)
    torch_time = benchmark(replication_pad_3d_torch, x_torch, padding)

    ratio = ms_time / torch_time
    print(f"ReplicationPad3D small: MS={ms_time:.4f}ms, "
          f"PyTorch={torch_time:.4f}ms, Ratio={ratio:.2f}")
    assert ms_time < torch_time * 1.1, f"MS slow: {ratio:.2f}x"


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_perf_replication_pad_3d_medium():
    """
    Feature: Performance test for replication_pad_3d with medium tensors.
    Description: Benchmark replication_pad_3d with medium tensor (2x4x16x16x16).
    Expectation: MindSpore performance within 1.1x of PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (2, 4, 16, 16, 16)
    padding = (2, 2, 2, 2, 2, 2)

    x_ms = ms.Tensor(np.random.uniform(-1, 1, shape).astype(np.float32))
    x_torch = torch.tensor(np.random.uniform(-1, 1, shape).astype(np.float32))

    ms_time = benchmark(replication_pad_3d_ms, x_ms, padding)
    torch_time = benchmark(replication_pad_3d_torch, x_torch, padding)

    ratio = ms_time / torch_time
    print(f"ReplicationPad3D medium: MS={ms_time:.4f}ms, "
          f"PyTorch={torch_time:.4f}ms, Ratio={ratio:.2f}")
    assert ms_time < torch_time * 1.1, f"MS slow: {ratio:.2f}x"


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_perf_replication_pad_3d_large():
    """
    Feature: Performance test for replication_pad_3d with large tensors.
    Description: Benchmark replication_pad_3d with large tensor (4x8x32x32x32).
    Expectation: MindSpore performance within 1.1x of PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (4, 8, 32, 32, 32)
    padding = (3, 3, 3, 3, 3, 3)

    x_ms = ms.Tensor(np.random.uniform(-1, 1, shape).astype(np.float32))
    x_torch = torch.tensor(np.random.uniform(-1, 1, shape).astype(np.float32))

    ms_time = benchmark(replication_pad_3d_ms, x_ms, padding)
    torch_time = benchmark(replication_pad_3d_torch, x_torch, padding)

    ratio = ms_time / torch_time
    print(f"ReplicationPad3D large: MS={ms_time:.4f}ms, "
          f"PyTorch={torch_time:.4f}ms, Ratio={ratio:.2f}")
    assert ms_time < torch_time * 1.1, f"MS slow: {ratio:.2f}x"


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('padding', [
    (0, 0, 0, 0, 0, 0),
    (1, 1, 1, 1, 1, 1),
    (2, 2, 2, 2, 2, 2),
    (1, 2, 1, 2, 1, 2),
    (0, 1, 2, 3, 4, 5)
])
def test_perf_replication_pad_3d_different_padding(padding):
    """
    Feature: Performance test for replication_pad_3d with different padding values.
    Description: Benchmark replication_pad_3d with various padding configurations.
    Expectation: MindSpore performance within 1.1x of PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (2, 4, 16, 16, 16)
    x_ms = ms.Tensor(np.random.uniform(-1, 1, shape).astype(np.float32))
    x_torch = torch.tensor(np.random.uniform(-1, 1, shape).astype(np.float32))

    ms_time = benchmark(replication_pad_3d_ms, x_ms, padding)
    torch_time = benchmark(replication_pad_3d_torch, x_torch, padding)

    ratio = ms_time / torch_time
    print(f"ReplicationPad3D padding={padding}: MS={ms_time:.4f}ms, "
          f"PyTorch={torch_time:.4f}ms, Ratio={ratio:.2f}")
    assert ms_time < torch_time * 1.1, f"MS slow: {ratio:.2f}x"


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_perf_replication_pad_3d_different_dtypes(dtype):
    """
    Feature: Performance test for replication_pad_3d with different dtypes.
    Description: Benchmark replication_pad_3d with float32 and float64.
    Expectation: MindSpore performance within 1.1x of PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (2, 4, 16, 16, 16)
    padding = (1, 1, 1, 1, 1, 1)

    x_ms = ms.Tensor(np.random.uniform(-1, 1, shape).astype(dtype))
    x_torch = torch.tensor(np.random.uniform(-1, 1, shape).astype(dtype))

    ms_time = benchmark(replication_pad_3d_ms, x_ms, padding)
    torch_time = benchmark(replication_pad_3d_torch, x_torch, padding)

    ratio = ms_time / torch_time
    print(f"ReplicationPad3D dtype={dtype.__name__}: MS={ms_time:.4f}ms, "
          f"PyTorch={torch_time:.4f}ms, Ratio={ratio:.2f}")
    assert ms_time < torch_time * 1.1, f"MS slow: {ratio:.2f}x"


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('batch_size', [8, 16])
def test_perf_replication_pad_3d_batch(batch_size):
    """
    Feature: Performance test for replication_pad_3d with larger batch sizes.
    Description: Benchmark replication_pad_3d with batch_size=8 and 16.
    Expectation: MindSpore performance within 1.1x of PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (batch_size, 2, 16, 16, 16)
    padding = (1, 1, 1, 1, 1, 1)

    x_ms = ms.Tensor(np.random.uniform(-1, 1, shape).astype(np.float32))
    x_torch = torch.tensor(np.random.uniform(-1, 1, shape).astype(np.float32))

    ms_time = benchmark(replication_pad_3d_ms, x_ms, padding)
    torch_time = benchmark(replication_pad_3d_torch, x_torch, padding)

    ratio = ms_time / torch_time
    print(f"ReplicationPad3D batch={batch_size}: MS={ms_time:.4f}ms, "
          f"PyTorch={torch_time:.4f}ms, Ratio={ratio:.2f}")
    assert ms_time < torch_time * 1.1, f"MS slow: {ratio:.2f}x"


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_perf_replication_pad_3d_asymmetric_padding():
    """
    Feature: Performance test for replication_pad_3d with asymmetric padding.
    Description: Benchmark replication_pad_3d with asymmetric padding values.
    Expectation: MindSpore performance within 1.1x of PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (2, 4, 16, 16, 16)
    padding = (0, 2, 0, 2, 0, 2)

    x_ms = ms.Tensor(np.random.uniform(-1, 1, shape).astype(np.float32))
    x_torch = torch.tensor(np.random.uniform(-1, 1, shape).astype(np.float32))

    ms_time = benchmark(replication_pad_3d_ms, x_ms, padding)
    torch_time = benchmark(replication_pad_3d_torch, x_torch, padding)

    ratio = ms_time / torch_time
    print(f"ReplicationPad3D asymmetric: MS={ms_time:.4f}ms, "
          f"PyTorch={torch_time:.4f}ms, Ratio={ratio:.2f}")
    assert ms_time < torch_time * 1.1, f"MS slow: {ratio:.2f}x"


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_perf_replication_pad_3d_very_large():
    """
    Feature: Performance test for replication_pad_3d with very large tensors.
    Description: Benchmark replication_pad_3d with very large tensor (8x16x64x64x64).
    Expectation: MindSpore performance within 1.1x of PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (8, 16, 64, 64, 64)
    padding = (4, 4, 4, 4, 4, 4)

    x_ms = ms.Tensor(np.random.uniform(-1, 1, shape).astype(np.float32))
    x_torch = torch.tensor(np.random.uniform(-1, 1, shape).astype(np.float32))

    ms_time = benchmark(replication_pad_3d_ms, x_ms, padding)
    torch_time = benchmark(replication_pad_3d_torch, x_torch, padding)

    ratio = ms_time / torch_time
    print(f"ReplicationPad3D very large: MS={ms_time:.4f}ms, "
          f"PyTorch={torch_time:.4f}ms, Ratio={ratio:.2f}")
    assert ms_time < torch_time * 1.1, f"MS slow: {ratio:.2f}x"


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_perf_replication_pad_3d_zero_padding():
    """
    Feature: Performance test for replication_pad_3d with zero padding.
    Description: Benchmark replication_pad_3d with zero padding (identity operation).
    Expectation: MindSpore performance within 1.1x of PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (4, 8, 32, 32, 32)
    padding = (0, 0, 0, 0, 0, 0)

    x_ms = ms.Tensor(np.random.uniform(-1, 1, shape).astype(np.float32))
    x_torch = torch.tensor(np.random.uniform(-1, 1, shape).astype(np.float32))

    ms_time = benchmark(replication_pad_3d_ms, x_ms, padding)
    torch_time = benchmark(replication_pad_3d_torch, x_torch, padding)

    ratio = ms_time / torch_time
    print(f"ReplicationPad3D zero padding: MS={ms_time:.4f}ms, "
          f"PyTorch={torch_time:.4f}ms, Ratio={ratio:.2f}")
    assert ms_time < torch_time * 1.1, f"MS slow: {ratio:.2f}x"


if __name__ == '__main__':
    test_perf_replication_pad_3d_small()
    test_perf_replication_pad_3d_medium()
    test_perf_replication_pad_3d_large()
    test_perf_replication_pad_3d_different_padding((1, 1, 1, 1, 1, 1))
    test_perf_replication_pad_3d_different_dtypes(np.float32)
    test_perf_replication_pad_3d_batch(8)
