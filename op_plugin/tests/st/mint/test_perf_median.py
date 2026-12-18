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
""" median op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import numpy as np
import pytest


def generate_random_input(shape, dtype):
    """Generate random input for median operation"""
    return np.random.randn(*shape).astype(dtype)


def median_forward_perf(input, dim=-1, keepdim=False):
    """Get forward performance of MindSpore median operation"""
    op = mint.median
    print("================shape: ", input.shape)

    # Warm-up runs
    for _ in range(1000):
        output = op(input, dim=dim, keepdim=keepdim)

    _pynative_executor.sync()
    start = time.time()
    # Formal timed runs
    for _ in range(1000):
        output = op(input, dim=dim, keepdim=keepdim)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input, dim=-1, keepdim=False):
    """Get forward performance of PyTorch median operation as reference"""
    op = torch.median
    print("================shape: ", input.shape)

    # Warm-up runs
    for _ in range(1000):
        output = op(input, dim=dim, keepdim=keepdim)

    start = time.time()
    # Formal timed runs
    for _ in range(1000):
        output = op(input, dim=dim, keepdim=keepdim)
    end = time.time()

    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_median_perf(mode):
    """
    Feature: median forward performance.
    Description: test median op performance between MindSpore and PyTorch.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input = generate_random_input(shape, np.float32)
    ms_perf = median_forward_perf(ms.Tensor(input))
    expect_perf = generate_expect_forward_perf(torch.Tensor(input))
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
