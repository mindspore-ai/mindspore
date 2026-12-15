# Copyright 2025 Huawei Technologies Co., Ltd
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
"""select op performance test case"""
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


def select_forward_perf(input_tensor, dim, index):
    """Get MindSpore select operator forward performance"""
    op = mint.select
    print("================shape: ", input_tensor.shape,
          " -> select dim:", dim, " index:", index)

    # Warm-up run to exclude initialization time of first call
    for _ in range(1000):
        _ = op(input_tensor, dim, index)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = op(input_tensor, dim, index)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def select_forward_perf_torch(input_tensor, dim, index):
    """Get PyTorch select operator forward performance"""
    op = torch.select
    print("================shape: ", input_tensor.shape,
          " -> select dim:", dim, " index:", index)

    # Warm-up run to exclude initialization time of first call
    for _ in range(1000):
        _ = op(input_tensor, dim, index)

    start = time.time()
    for _ in range(1000):
        _ = op(input_tensor, dim, index)
    end = time.time()

    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('shape,dim,index', [
    ((2, 3, 4), 1, 1),
    ((10, 20, 30), 1, 10),
    ((100, 50), 0, 50),
    ((1000, 100), 1, 50),
    ((2, 3, 4, 5), 2, 2),
    ((10, 10, 10, 10), 3, 5),
    ((50, 100, 20), 1, 50),
    ((200, 100, 50), 0, 100),
])
def test_select_forward_performance(shape, dim, index):
    """
    Feature: Select forward performance test
    Description: Test mint.select forward performance
    Expectation: Performance meets requirements
    """
    ms.set_device("CPU")
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    dtype = np.float32
    x = generate_random_input(shape, dtype)
    ms_input = ms.tensor(x)
    torch_input = torch.tensor(x)

    ms_time = select_forward_perf(ms_input, dim, index)
    torch_time = select_forward_perf_torch(torch_input, dim, index)

    print(f"MindSpore forward time: {ms_time:.6f}s")
    print(f"PyTorch forward time: {torch_time:.6f}s")
    print(f"Speedup: {torch_time / ms_time:.2f}x")

    # Performance threshold: MindSpore should be within 2x of PyTorch
    assert ms_time < torch_time * 2 + BACKGROUND_NOISE, \
        f"Performance regression: MS {ms_time:.6f}s vs Torch \
{torch_time:.6f}s"
