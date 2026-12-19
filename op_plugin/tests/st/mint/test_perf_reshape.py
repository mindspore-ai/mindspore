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
"""reshape op performance test case"""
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


def reshape_forward_perf(input_tensor, new_shape):
    """Get MindSpore reshape operator forward performance"""
    op = mint.reshape
    print("================shape: ", input_tensor.shape,
          " -> new shape:", new_shape)

    # Warm-up run to exclude initialization time of first call
    for _ in range(1000):
        _ = op(input_tensor, new_shape)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = op(input_tensor, new_shape)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def reshape_forward_perf_torch(input_tensor, new_shape):
    """Get PyTorch reshape operator forward performance"""
    op = torch.reshape
    print("================shape: ", input_tensor.shape,
          " -> new shape:", new_shape)

    # Warm-up run to exclude initialization time of first call
    for _ in range(1000):
        _ = op(input_tensor, new_shape)

    start = time.time()
    for _ in range(1000):
        _ = op(input_tensor, new_shape)
    end = time.time()

    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('shape,new_shape', [
    ((2, 3, 4), (6, 4)),
    ((10, 20, 30), (200, 30)),
    ((100, 50), (50, 100)),
    ((1000, 100), (100, 1000)),
    ((2, 3, 4, 5), (6, 20)),
    ((10, 10, 10, 10), (100, 100)),
])
def test_reshape_forward_performance(shape, new_shape):
    """
    Feature: Reshape forward performance test
    Description: Test mint.reshape forward performance
    Expectation: Performance meets requirements
    """
    ms.set_device("CPU")
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    dtype = np.float32
    x = generate_random_input(shape, dtype)
    ms_input = ms.tensor(x)
    torch_input = torch.tensor(x)

    ms_time = reshape_forward_perf(ms_input, new_shape)
    torch_time = reshape_forward_perf_torch(torch_input, new_shape)

    print(f"MindSpore forward time: {ms_time:.6f}s")
    print(f"PyTorch forward time: {torch_time:.6f}s")
    print(f"Speedup: {torch_time / ms_time:.2f}x")

    # Performance threshold: MindSpore should be within 2x of PyTorch
    assert ms_time < torch_time * 2 + BACKGROUND_NOISE, \
        f"Performance regression: MS {ms_time:.6f}s vs Torch {torch_time:.6f}s"
