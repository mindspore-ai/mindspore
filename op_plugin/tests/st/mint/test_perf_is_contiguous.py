#!/usr/bin/env python3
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
"""is_contiguous op performance test case"""
import time
import numpy as np
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import pytest


def generate_random_input(shape, dtype):
    """Generate random input data."""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-10, 10, size=shape).astype(dtype)
    return np.random.uniform(-10, 10, size=shape).astype(dtype)


def is_contiguous_forward_perf(input_tensor):
    """Get MindSpore Tensor.is_contiguous forward performance."""
    for _ in range(1000):
        _ = input_tensor.is_contiguous()
    _pynative_executor.sync()
    start_time = time.time()
    for _ in range(1000):
        _ = input_tensor.is_contiguous()
    _pynative_executor.sync()
    end_time = time.time()
    return end_time - start_time


def generate_expect_forward_perf(input_tensor):
    """Get PyTorch Tensor.is_contiguous forward performance."""
    for _ in range(1000):
        _ = input_tensor.is_contiguous()
    start_time = time.time()
    for _ in range(1000):
        _ = input_tensor.is_contiguous()
    end_time = time.time()
    return end_time - start_time


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_is_contiguous_perf_contiguous_tensor(mode):
    """
    Feature: is_contiguous performance on contiguous tensor.
    Description: Test Tensor.is_contiguous performance with contiguous input.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    assert mode == "pynative"
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (1024, 1024, 4)
    input_data = generate_random_input(shape, np.float32)

    torch_tensor = torch.tensor(input_data)
    ms_tensor = ms.Tensor(input_data)

    # Verify tensors are contiguous
    assert torch_tensor.is_contiguous()
    assert ms_tensor.is_contiguous()

    ms_perf = is_contiguous_forward_perf(ms_tensor)
    expect_perf = generate_expect_forward_perf(torch_tensor)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_is_contiguous_perf_non_contiguous_tensor(mode):
    """
    Feature: is_contiguous performance on non-contiguous tensor.
    Description: Test Tensor.is_contiguous performance with non-contiguous input.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    assert mode == "pynative"
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (1024, 1024, 4)
    input_data = generate_random_input(shape, np.float32)

    # Create non-contiguous tensor
    torch_base = torch.tensor(input_data)
    torch_non_contiguous = torch_base.transpose(0, 1)
    assert not torch_non_contiguous.is_contiguous()

    ms_base = ms.Tensor(input_data)
    ms_non_contiguous = mint.transpose(ms_base, 0, 1)
    assert not ms_non_contiguous.is_contiguous()

    ms_perf = is_contiguous_forward_perf(ms_non_contiguous)
    expect_perf = generate_expect_forward_perf(torch_non_contiguous)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_is_contiguous_perf_large_tensor(mode):
    """
    Feature: is_contiguous performance on large tensor.
    Description: Test Tensor.is_contiguous performance with large input.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    assert mode == "pynative"
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (1024, 1024, 1024)
    input_data = generate_random_input(shape, np.float32)

    torch_tensor = torch.tensor(input_data)
    ms_tensor = ms.Tensor(input_data)

    ms_perf = is_contiguous_forward_perf(ms_tensor)
    expect_perf = generate_expect_forward_perf(torch_tensor)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
def test_is_contiguous_perf_dtype(mode, dtype):
    """
    Feature: is_contiguous performance across dtypes.
    Description: Test Tensor.is_contiguous performance with different dtypes.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    assert mode == "pynative"
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (512, 512, 4)
    input_data = generate_random_input(shape, dtype)

    torch_dtype_map = {
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.int32: torch.int32,
    }

    torch_tensor = torch.tensor(input_data, dtype=torch_dtype_map[dtype])
    ms_tensor = ms.Tensor(input_data)

    ms_perf = is_contiguous_forward_perf(ms_tensor)
    expect_perf = generate_expect_forward_perf(torch_tensor)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
