# Copyright 2024 Huawei Technologies Co., Ltd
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
""" dstack op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import torch
import numpy as np
import pytest
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark


def generate_random_inputs(shape, dtype):
    """Generate random non-negative inputs suitable for dstack operation"""
    # Generate two groups of random data with the same shape for dstack concatenation
    input1 = np.random.randn(*shape).astype(dtype)
    input2 = np.random.randn(*shape).astype(dtype)
    return input1, input2


def dstack_forward_perf(input1, input2):
    """Get forward performance of MindSpore dstack operation"""
    op = mint.dstack
    print("================input shape: ", input1.shape)

    # Warm-up runs to stabilize performance measurement
    for _ in range(1000):
        output = op((input1, input2))

    _pynative_executor.sync()
    start = time.time()
    # Formal timed runs for performance measurement
    for _ in range(1000):
        output = op((input1, input2))
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input1, input2):
    """Get forward performance of PyTorch dstack operation as reference"""
    op = torch.dstack
    print("================input shape: ", input1.shape)

    # Warm-up runs to stabilize performance measurement
    for _ in range(1000):
        output = op((input1, input2))

    start = time.time()
    # Formal timed runs for performance measurement
    for _ in range(1000):
        output = op((input1, input2))
    end = time.time()

    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_dstack_perf(mode):
    """
    Feature: dstack forward performance.
    Description: test dstack op performance between MindSpore and PyTorch.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    # Define input shape for dstack test (suitable for multi-dimensional concatenation)
    shape = (100, 100, 100)
    input1, input2 = generate_random_inputs(shape, np.float32)
    # Measure MindSpore dstack performance
    ms_perf = dstack_forward_perf(ms.Tensor(input1), ms.Tensor(input2))
    # Measure PyTorch dstack performance as reference
    expect_perf = generate_expect_forward_perf(torch.Tensor(input1), torch.Tensor(input2))
    # Verify MindSpore performance is within acceptable range (110% of PyTorch)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
