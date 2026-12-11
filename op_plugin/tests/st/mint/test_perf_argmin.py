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
""" argmin op performance test case """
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
    """Generate test data."""
    return np.random.randn(*shape).astype(dtype)


def argmin_forward_perf(input, dim=None, keepdim=False):
    """get ms op forward performance"""
    op = mint.argmin
    print("================shape: ", input.shape)

    for _ in range(100):
        if dim is None:
            output = op(input)
        else:
            output = op(input, dim=dim, keepdim=keepdim)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(100):
        if dim is None:
            output = op(input)
        else:
            output = op(input, dim=dim, keepdim=keepdim)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input, dim=None, keepdim=False):
    """get torch op forward performance"""
    op = torch.argmin
    print("================shape: ", input.shape)

    for _ in range(100):
        output = op(input, dim=dim, keepdim=keepdim)

    start = time.time()
    for _ in range(100):
        output = op(input, dim=dim, keepdim=keepdim)
    end = time.time()

    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level2', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_argmin_perf(mode):
    """
    Feature: standard forward performance.
    Description: test argmin op performance.
    Expectation: expect performance OK.
    """
    shape = (100, 100, 100)
    input = generate_random_input(shape, np.float32)
    ms_perf = argmin_forward_perf(ms.Tensor(input))
    expect_perf = generate_expect_forward_perf(torch.Tensor(input))
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level2', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_argmin_perf_with_dim(mode):
    """
    Feature: standard forward performance with dim parameter.
    Description: test argmin op performance with dim parameter.
    Expectation: expect performance OK.
    """
    shape = (100, 100, 100)
    input = generate_random_input(shape, np.float32)
    ms_perf = argmin_forward_perf(ms.Tensor(input), dim=1, keepdim=True)
    expect_perf = generate_expect_forward_perf(torch.Tensor(input), dim=1, keepdim=True)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
