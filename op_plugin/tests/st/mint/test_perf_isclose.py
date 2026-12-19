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
""" isclose op performance test case """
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
    """Generate random inputs for isclose operation"""
    input1 = np.random.randn(*shape).astype(dtype)
    input2 = np.random.randn(*shape).astype(dtype)
    return input1, input2


def isclose_forward_perf(input1, input2, rtol=1e-05, atol=1e-08):
    """Get MindSpore isclose forward performance"""
    op = mint.isclose
    print("================shape: ", input1.shape)

    # Warm-up run
    for _ in range(1000):
        output = op(input1, input2, rtol, atol)

    _pynative_executor.sync()
    start = time.time()
    # Formal timing run
    for _ in range(1000):
        output = op(input1, input2, rtol, atol)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input1, input2, rtol=1e-05, atol=1e-08):
    """Get PyTorch isclose forward performance as reference"""
    op = torch.isclose
    print("================shape: ", input1.shape)

    # Warm-up run
    for _ in range(1000):
        output = op(input1, input2, rtol=rtol, atol=atol)

    start = time.time()
    # Formal timing run
    for _ in range(1000):
        output = op(input1, input2, rtol=rtol, atol=atol)
    end = time.time()

    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_isclose_perf(mode):
    """
    Feature: isclose forward performance.
    Description: test isclose op performance between MindSpore and PyTorch.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input1, input2 = generate_random_inputs(shape, np.float32)
    ms_perf = isclose_forward_perf(ms.Tensor(input1), ms.Tensor(input2))
    expect_perf = generate_expect_forward_perf(torch.Tensor(input1), torch.Tensor(input2))
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
