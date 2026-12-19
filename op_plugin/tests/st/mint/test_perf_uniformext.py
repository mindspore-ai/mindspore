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
""" uniform op performance test case """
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
    if np.issubdtype(dtype, np.floating):
        return np.random.uniform(-10, 10, shape).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def uniform_forward_perf(input_tensor, from_val, to_val):
    """get ms op forward performance"""
    print("================shape: ", input_tensor.shape)

    for _ in range(1000):
        output = input_tensor.clone()
        output.uniform_(from_val, to_val)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = input_tensor.clone()
        output.uniform_(from_val, to_val)
    _pynative_executor.sync()
    end = time.time()

    print("MindSpore Uniform e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input_tensor, from_val, to_val):
    """get torch op forward performance"""
    print("================shape: ", input_tensor.shape)

    for _ in range(1000):
        output = input_tensor.clone()
        output.uniform_(from_val, to_val)

    start = time.time()
    for _ in range(1000):
        output = input_tensor.clone()
        output.uniform_(from_val, to_val)
    end = time.time()

    print("Torch uniform_ e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_uniform_perf(mode):
    """
    Feature: standard forward performance.
    Description: test uniform op performance.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (1000, 1000)
    input_data = generate_random_input(shape, np.float32)
    from_val, to_val = 0.0, 1.0

    ms_input = ms.Tensor(input_data)
    torch_input = torch.tensor(input_data)

    ms_perf = uniform_forward_perf(ms_input, from_val, to_val)
    expect_perf = generate_expect_forward_perf(torch_input, from_val, to_val)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
