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
""" hardshrink op performance test case """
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
    return np.random.uniform(-10, 10, shape).astype(dtype)


def hardshrink_forward_perf(input, lambd):
    """get ms op forward performance"""
    op = mint.nn.functional.hardshrink
    print("================shape: ", input.shape)

    for _ in range(1000):
        output = op(input, lambd=lambd)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(input, lambd=lambd)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input, lambd):
    """get torch op forward performance"""
    op = torch.nn.functional.hardshrink
    print("================shape: ", input.shape)

    for _ in range(1000):
        output = op(input, lambd=lambd)

    start = time.time()
    for _ in range(1000):
        output = op(input, lambd=lambd)
    end = time.time()

    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_hardshrink_perf(mode):
    """
    Feature: standard forward performance.
    Description: test hardshrink op performance.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (10, 10, 10, 10, 10, 10)
    lambd = 0.5
    input_data = generate_random_input(shape, np.float32)

    ms_input = ms.Tensor(input_data)
    torch_input = torch.Tensor(input_data)

    ms_perf = hardshrink_forward_perf(ms_input, lambd)
    expect_perf = generate_expect_forward_perf(torch_input, lambd)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
