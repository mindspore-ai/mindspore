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
"""chunk op performance test case"""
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


def chunk_forward_perf(input_tensor, chunks, dim):
    """Get MindSpore chunk operator forward performance"""
    op = mint.chunk
    print("================shape: ", input_tensor.shape,
          " chunks:", chunks, " dim:", dim)

    # Warm-up run to exclude initialization time of first call
    for _ in range(1000):
        _ = op(input_tensor, chunks, dim)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = op(input_tensor, chunks, dim)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def chunk_forward_perf_torch(input_tensor, chunks, dim):
    """Get PyTorch chunk operator forward performance"""
    op = torch.chunk
    print("================shape: ", input_tensor.shape,
          " chunks:", chunks, " dim:", dim)

    # Warm-up run to exclude initialization time of first call
    for _ in range(1000):
        _ = op(input_tensor, chunks, dim)

    start = time.time()
    for _ in range(1000):
        _ = op(input_tensor, chunks, dim)
    end = time.time()

    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('shape,chunks,dim', [
    ((6, 8, 4), 2, 0),
    ((12, 16), 3, 0),
    ((10, 20, 30), 5, 1),
    ((100, 50), 10, 0),
    ((1000, 100), 20, 0),
    ((8, 16, 24, 32), 4, 2),
    ((20, 30, 40), 5, 2),
])
def test_chunk_forward_performance(shape, chunks, dim):
    """
    Feature: Chunk forward performance test
    Description: Test mint.chunk forward performance
    Expectation: Performance meets requirements
    """
    ms.set_device("CPU")
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    dtype = np.float32
    x = generate_random_input(shape, dtype)
    ms_input = ms.tensor(x)
    torch_input = torch.tensor(x)

    ms_time = chunk_forward_perf(ms_input, chunks, dim)
    torch_time = chunk_forward_perf_torch(torch_input, chunks, dim)

    print(f"MindSpore forward time: {ms_time:.6f}s")
    print(f"PyTorch forward time: {torch_time:.6f}s")
    print(f"Speedup: {torch_time / ms_time:.2f}x")

    # Performance threshold: MindSpore should be within 2x of PyTorch
    assert ms_time < torch_time * 2 + BACKGROUND_NOISE, \
        f"Performance regression: MS {ms_time:.6f}s vs Torch {torch_time:.6f}s"
