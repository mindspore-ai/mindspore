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
"""clamp_ op performance test case"""
# pylint: disable=import-error,W0613
import time
import mindspore as ms
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import numpy as np
import pytest


def generate_random_input(shape, dtype):
    """Generate random input data."""
    return np.random.randn(*shape).astype(dtype)


def clamp_scalar_forward_perf(input_data, min_val, max_val):
    """Get MindSpore clamp_ scalar forward performance."""
    input_tensor = ms.Tensor(input_data)
    for _ in range(1000):
        _ = input_tensor.clamp_(min=min_val, max=max_val)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = input_tensor.clamp_(min=min_val, max=max_val)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def generate_expect_clamp_scalar_forward_perf(input_data, min_val, max_val):
    """Get PyTorch clamp_ scalar forward performance."""
    input_tensor = torch.Tensor(input_data)
    for _ in range(1000):
        _ = input_tensor.clamp_(min=min_val, max=max_val)

    start = time.time()
    for _ in range(1000):
        _ = input_tensor.clamp_(min=min_val, max=max_val)
    end = time.time()
    return end - start


def clamp_tensor_forward_perf(input_data, min_data, max_data):
    """Get MindSpore clamp_ tensor forward performance."""
    input_tensor = ms.Tensor(input_data)
    min_tensor = ms.Tensor(min_data)
    max_tensor = ms.Tensor(max_data)
    for _ in range(1000):
        _ = input_tensor.clamp_(min=min_tensor, max=max_tensor)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = input_tensor.clamp_(min=min_tensor, max=max_tensor)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def generate_expect_clamp_tensor_forward_perf(input_data, min_data, max_data):
    """Get PyTorch clamp_ tensor forward performance."""
    input_tensor = torch.Tensor(input_data)
    min_tensor = torch.Tensor(min_data)
    max_tensor = torch.Tensor(max_data)
    for _ in range(1000):
        _ = input_tensor.clamp_(min=min_tensor, max=max_tensor)

    start = time.time()
    for _ in range(1000):
        _ = input_tensor.clamp_(min=min_tensor, max=max_tensor)
    end = time.time()
    return end - start


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_perf_clamp__scalar(mode):  # pylint: disable=unused-argument
    """
    Feature: standard forward performance for scalar clamp_.
    Description: test clamp_ performance with scalar min/max values.
    Expectation: MindSpore performance is within 110% of PyTorch.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input_data = generate_random_input(shape, np.float32)
    min_val = -0.5
    max_val = 0.5
    ms_perf = clamp_scalar_forward_perf(input_data, min_val, max_val)
    expect_perf = generate_expect_clamp_scalar_forward_perf(input_data, min_val, max_val)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_perf_clamp__tensor(mode):  # pylint: disable=unused-argument
    """
    Feature: standard forward performance for tensor clamp_.
    Description: test clamp_ performance with tensor min/max values.
    Expectation: MindSpore performance is within 110% of PyTorch.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input_data = generate_random_input(shape, np.float32)
    min_data = np.full(shape, -0.5, dtype=np.float32)
    max_data = np.full(shape, 0.5, dtype=np.float32)
    ms_perf = clamp_tensor_forward_perf(input_data, min_data, max_data)
    expect_perf = generate_expect_clamp_tensor_forward_perf(input_data, min_data, max_data)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
