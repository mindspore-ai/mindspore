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
""" all op performance test case """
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


def generate_random_input(shape, dtype=np.bool_):
    """Generate test data."""
    return np.random.randint(0, 2, size=shape, dtype=dtype)


def all_forward_perf(input_tensor, dim=None, keepdim=False):
    """get ms op forward performance"""
    op = mint.all
    print("================shape: ", input_tensor.shape)
    for _ in range(1000):
        output = op(input_tensor, dim=dim, keepdim=keepdim)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(input_tensor, dim=dim, keepdim=keepdim)
    _pynative_executor.sync()
    end = time.time()
    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input_tensor, dim=None, keepdim=False):
    """get torch op forward performance"""
    op = torch.all
    print("================shape: ", input_tensor.shape)
    for _ in range(1000):
        output = op(input_tensor, dim=dim, keepdim=keepdim)
    start = time.time()
    for _ in range(1000):
        output = op(input_tensor, dim=dim, keepdim=keepdim)
    end = time.time()
    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('dim', [1])
@pytest.mark.parametrize('keepdim', [True, False])
def test_all_perf(mode, dim, keepdim):
    """
    Feature: all forward performance.
    Description: test all op performance between MindSpore and PyTorch.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (10, 10, 10, 10, 10)
    input_np = generate_random_input(shape)
    ms_input = ms.Tensor(input_np)
    torch_input = torch.tensor(input_np)

    ms_perf = all_forward_perf(ms_input, dim=dim, keepdim=keepdim)
    expect_perf = generate_expect_forward_perf(torch_input, dim=dim, keepdim=keepdim)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
