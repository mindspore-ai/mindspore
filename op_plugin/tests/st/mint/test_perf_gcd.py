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
""" gcd op performance test case """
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
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-1000, 1000, shape).astype(dtype)
    return np.random.randn(*shape).astype(dtype)


def gcd_forward_perf(input_x, input_y):
    """get ms op forward performance"""
    op = mint.gcd
    print("================shape: ", input_x.shape)

    for _ in range(1000):
        output = op(input_x, input_y)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(input_x, input_y)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input_x, input_y):
    """get torch op forward performance"""
    op = torch.gcd
    print("================shape: ", input_x.shape)

    for _ in range(1000):
        output = op(input_x, input_y)

    start = time.time()
    for _ in range(1000):
        output = op(input_x, input_y)
    end = time.time()

    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_gcd_perf(mode):
    """
    Feature: standard forward performance.
    Description: test gcd op performance.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (10, 10, 10, 10, 10, 10)
    dtype = np.int64
    input_x = generate_random_input(shape, dtype)
    input_y = generate_random_input(shape, dtype)
    ms_perf = gcd_forward_perf(ms.tensor(input_x), ms.tensor(input_y))
    expect_perf = generate_expect_forward_perf(
        torch.tensor(input_x), torch.tensor(input_y))
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
