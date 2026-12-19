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
""" roll op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import mindspore as ms
from mindspore.common.api import _pynative_executor
import torch
import numpy as np
import pytest

from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    """Generate random input data for testing"""
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(-10, 10, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-10, 10, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    if np.issubdtype(dtype, np.bool_):
        return np.random.choice([True, False], shape).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def roll_forward_perf(input_tensor, shifts, dims):
    """get ms op forward performance"""
    print("================input shape: ", input_tensor.shape)
    print("================shifts: ", shifts)
    print("================dims: ", dims)

    for _ in range(1000):
        output = input_tensor.roll(shifts, dims)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = input_tensor.roll(shifts, dims)
    _pynative_executor.sync()
    end = time.time()

    print("MindSpore roll e2e time: ", (end-start))
    return end-start


def generate_expect_forward_perf(input_tensor, shifts, dims):
    """get torch op forward performance"""
    print("================input shape: ", input_tensor.shape)
    print("================shifts: ", shifts)
    print("================dims: ", dims)

    for _ in range(1000):
        output = input_tensor.roll(shifts, dims)

    start = time.time()
    for _ in range(1000):
        output = input_tensor.roll(shifts, dims)
    end = time.time()

    print("Torch roll e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_roll_perf(mode):
    """
    Feature: standard forward performance.
    Description: test roll op performance.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    input_shape = (50, 50)
    shifts = 100
    dims = 0
    input_data = generate_random_input(input_shape, np.float32)

    ms_input = ms.Tensor(input_data)
    torch_input = torch.tensor(input_data)

    ms_perf = roll_forward_perf(ms_input, shifts, dims)
    expect_perf = generate_expect_forward_perf(torch_input, shifts, dims)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
