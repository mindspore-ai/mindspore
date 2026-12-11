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
"""squeeze op performance test case"""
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


def squeeze_forward_perf(input_tensor, dim):
    """Get MindSpore squeeze operator forward performance"""
    op = mint.squeeze
    print("================shape: ", input_tensor.shape,
          " -> squeeze dim:", dim)

    # Warm-up run to exclude initialization time of first call
    for _ in range(1000):
        _ = op(input_tensor, dim)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = op(input_tensor, dim)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def squeeze_forward_perf_torch(input_tensor, dim):
    """Get PyTorch squeeze operator forward performance"""
    op = torch.squeeze
    print("================shape: ", input_tensor.shape,
          " -> squeeze dim:", dim)

    # Warm-up run to exclude initialization time of first call
    for _ in range(1000):
        _ = op(input_tensor, dim)

    start = time.time()
    for _ in range(1000):
        _ = op(input_tensor, dim)
    end = time.time()

    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('shape,dim', [
    ((2, 1, 3, 1, 4), 1),
    ((10, 1, 20, 1, 30), 1),
    ((100, 1, 50), 1),
    ((1000, 1, 100), 1),
    ((2, 1, 3, 1, 4, 1, 5), 1),
    ((10, 1, 10, 1, 10, 1, 10), 1),
])
def test_squeeze_forward_performance(shape, dim):
    """
    Feature: Squeeze forward performance test
    Description: Test mint.squeeze forward performance
    Expectation: Performance meets requirements
    """
    ms.set_device("CPU")
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    dtype = np.float32
    x = generate_random_input(shape, dtype)
    ms_input = ms.tensor(x)
    torch_input = torch.tensor(x)

    ms_time = squeeze_forward_perf(ms_input, dim)
    torch_time = squeeze_forward_perf_torch(torch_input, dim)

    print(f"MindSpore forward time: {ms_time:.6f}s")
    print(f"PyTorch forward time: {torch_time:.6f}s")
    print(f"Speedup: {torch_time / ms_time:.2f}x")

    # Performance threshold: MindSpore should be within 2x of PyTorch
    assert ms_time < torch_time * 2 + BACKGROUND_NOISE, \
        (f"Performance regression: MS {ms_time:.6f}s vs "
         f"Torch {torch_time:.6f}s")
