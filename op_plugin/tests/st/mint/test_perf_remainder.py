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
"""remainder op performance test case"""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613

import time

import mindspore as ms
import numpy as np
import pytest
import torch
from mindspore import mint
from mindspore.common.api import _pynative_executor

from tests.utils.mark_utils import arg_mark


BACKGROUND_NOISE = 0.05
PERF_LOOP = 300
PERF_SHAPE = (300, 300)


def generate_random_input(shape, dtype=np.float32):
    if np.issubdtype(dtype, np.integer):
        data = np.random.randint(-100, 100, shape).astype(dtype)
        return data
    return np.random.uniform(-100, 100, shape).astype(dtype)


def generate_non_zero_divisor(shape, dtype=np.float32):
    if np.issubdtype(dtype, np.integer):
        data = np.random.randint(-50, 50, shape).astype(dtype)
        return np.where(data == 0, 1, data)
    data = np.random.uniform(-20, 20, shape).astype(dtype)
    return np.where(data == 0, 1.0, data)


def remainder_forward_perf(input_x, other):
    """Measure MindSpore remainder forward latency over the fixed perf loop."""
    op = mint.remainder
    for _ in range(PERF_LOOP):
        _ = op(input_x, other)
    _pynative_executor.sync()

    start = time.time()
    for _ in range(PERF_LOOP):
        _ = op(input_x, other)
    _pynative_executor.sync()
    end = time.time()
    print(f"MindSpore {op} e2e time:", end - start)
    return end - start


def generate_expect_forward_perf(input_x, other):
    """Measure PyTorch remainder forward latency for the same perf workload."""
    op = torch.remainder
    for _ in range(PERF_LOOP):
        _ = op(input_x, other)

    start = time.time()
    for _ in range(PERF_LOOP):
        _ = op(input_x, other)
    end = time.time()
    print(f"Torch {op} e2e time:", end - start)
    return end - start


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_remainder_perf_tensor_tensor(mode):
    """
    Feature: standard forward performance.
    Description: test remainder op performance with tensor inputs.
    Expectation: expect performance OK.
    """
    np.random.seed(0)
    shape = PERF_SHAPE
    input_np = generate_random_input(shape, np.float32)
    other_np = generate_non_zero_divisor(shape, np.float32)
    ms_perf = remainder_forward_perf(ms.Tensor(input_np), ms.Tensor(other_np))
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), torch.tensor(other_np))
    assert ms_perf <= expect_perf * 1.1 + BACKGROUND_NOISE


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_remainder_perf_tensor_scalar(mode):
    """
    Feature: scalar forward performance.
    Description: test remainder op performance with tensor-scalar inputs.
    Expectation: expect performance OK.
    """
    np.random.seed(1)
    shape = PERF_SHAPE
    input_np = generate_random_input(shape, np.float32)
    other = 3.5
    ms_perf = remainder_forward_perf(ms.Tensor(input_np), other)
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), other)
    assert ms_perf <= expect_perf * 1.1 + BACKGROUND_NOISE


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_remainder_perf_broadcast(mode):
    """
    Feature: broadcast forward performance.
    Description: test remainder op performance with broadcast inputs.
    Expectation: expect performance OK.
    """
    np.random.seed(2)
    input_np = generate_random_input(PERF_SHAPE, np.float32)
    other_np = generate_non_zero_divisor((1, PERF_SHAPE[1]), np.float32)
    ms_perf = remainder_forward_perf(ms.Tensor(input_np), ms.Tensor(other_np))
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), torch.tensor(other_np))
    assert ms_perf <= expect_perf * 1.1 + BACKGROUND_NOISE


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_remainder_perf_int32(mode):
    """
    Feature: integer forward performance.
    Description: test remainder op performance with int32 tensor inputs.
    Expectation: expect performance OK.
    """
    np.random.seed(3)
    shape = PERF_SHAPE
    input_np = generate_random_input(shape, np.int32)
    other_np = generate_non_zero_divisor(shape, np.int32)
    ms_perf = remainder_forward_perf(ms.Tensor(input_np), ms.Tensor(other_np))
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np), torch.tensor(other_np))
    assert ms_perf <= expect_perf * 1.1 + BACKGROUND_NOISE
