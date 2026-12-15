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
""" new_full op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import mindspore as ms
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import numpy as np
import pytest


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.randn(*shape).astype(dtype)


def new_full_forward_perf(input, size, fill_value):
    """get ms new_full forward performance"""
    print("================shape: ", size)

    for _ in range(1000):
        _ = input.new_full(size, fill_value)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = input.new_full(size, fill_value)
    _pynative_executor.sync()
    end = time.time()

    print("MindSpore new_full e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input, size, fill_value):
    """get torch new_full forward performance"""
    print("================shape: ", size)

    for _ in range(1000):
        _ = input.new_full(size, fill_value)

    start = time.time()
    for _ in range(1000):
        _ = input.new_full(size, fill_value)
    end = time.time()

    print("Torch new_full e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize("dtype", [
    (ms.float16, torch.float16),
    (ms.float32, torch.float32),
    (ms.float64, torch.float64),
    (ms.int32, torch.int32),
    (ms.int64, torch.int64),
])
def test_new_full_perf_dtypes(dtype):
    """
    Feature: performance for new_full with various dtypes.
    Description: test new_full op performance with different data types.
    Expectation: expect performance OK.
    """
    ms_dtype, torch_dtype = dtype
    size = (50, 50, 10)

    if ms_dtype == ms.bool_:
        fill_value = True
    elif ms_dtype in [ms.int8, ms.int16, ms.int32, ms.int64, ms.uint8]:
        fill_value = 42
    else:
        fill_value = 1.5

    ms_input = ms.Tensor(1.0, dtype=ms_dtype)
    ms_perf = new_full_forward_perf(ms_input, size, fill_value)

    torch_input = torch.ones((), dtype=torch_dtype)
    expect_perf = generate_expect_forward_perf(torch_input, size, fill_value)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
