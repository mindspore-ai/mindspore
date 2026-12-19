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
""" std_mean op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import mindspore as ms
from mindspore import mint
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


def stdmean_forward_perf(input_tensor, dim, correction, keepdim):
    """get ms op forward performance"""
    print("================input shape: ", input_tensor.shape)
    print("================dim: ", dim)
    print("================correction: ", correction)
    print("================keepdim: ", keepdim)

    for _ in range(1000):
        if dim is None:
            std, mean = mint.std_mean(input_tensor, correction=correction, keepdim=keepdim)
        else:
            std, mean = mint.std_mean(input_tensor, dim=dim, correction=correction, keepdim=keepdim)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        if dim is None:
            std, mean = mint.std_mean(input_tensor, correction=correction, keepdim=keepdim)
        else:
            std, mean = mint.std_mean(input_tensor, dim=dim, correction=correction, keepdim=keepdim)
    _pynative_executor.sync()
    end = time.time()

    print("MindSpore std_mean e2e time: ", (end-start))
    return end-start


def generate_expect_forward_perf(input_tensor, dim, correction, keepdim):
    """get torch op forward performance"""
    print("================input shape: ", input_tensor.shape)
    print("================dim: ", dim)
    print("================correction: ", correction)
    print("================keepdim: ", keepdim)

    for _ in range(1000):
        if dim is None:
            std, mean = torch.std_mean(input_tensor, correction=correction, keepdim=keepdim)
        else:
            std, mean = torch.std_mean(input_tensor, dim=dim,
                                       correction=correction, keepdim=keepdim)

    start = time.time()
    for _ in range(1000):
        if dim is None:
            std, mean = torch.std_mean(input_tensor, correction=correction, keepdim=keepdim)
        else:
            std, mean = torch.std_mean(input_tensor, dim=dim,
                                       correction=correction, keepdim=keepdim)
    end = time.time()

    print("Torch std_mean e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_stdmean_perf(mode):
    """
    Feature: standard forward performance.
    Description: test std_mean op performance.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    input_shape = (100, 100)
    dim = 0
    correction = 1
    keepdim = False
    input_data = generate_random_input(input_shape, np.float32)

    ms_input = ms.Tensor(input_data)
    torch_input = torch.tensor(input_data)

    ms_perf = stdmean_forward_perf(ms_input, dim, correction, keepdim)
    expect_perf = generate_expect_forward_perf(torch_input, dim, correction, keepdim)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
