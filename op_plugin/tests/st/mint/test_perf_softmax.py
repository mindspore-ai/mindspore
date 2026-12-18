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
""" softmax op performance test case """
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


def softmax_forward_perf(input_tensor, dim):
    """get ms op forward performance"""
    op = mint.softmax
    print("================shape: ", input_tensor.shape, "dim:", dim)
    for _ in range(1000):
        output = op(input_tensor, dim)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(input_tensor, dim)
    _pynative_executor.sync()
    end = time.time()
    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input_tensor, dim):
    """get torch op forward performance"""
    op = torch.softmax
    print("================shape: ", input_tensor.shape, "dim:", dim)
    for _ in range(1000):
        output = op(input_tensor, dim=dim)
    start = time.time()
    for _ in range(1000):
        output = op(input_tensor, dim=dim)
    end = time.time()
    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_softmax_perf_basic(mode):
    """
    Feature: softmax forward performance.
    Description: test softmax op performance between MindSpore and PyTorch.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    shape = (1000, 500)
    dim = -1
    input_np = generate_random_input(shape, np.float32)
    ms_input = ms.Tensor(input_np)
    torch_input = torch.tensor(input_np, dtype=torch.float32)
    ms_perf = softmax_forward_perf(ms_input, dim)
    expect_perf = generate_expect_forward_perf(torch_input, dim)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_softmax_perf_3d(mode):
    """
    Feature: softmax forward performance on 3D tensors.
    Description: test softmax op performance with 3D tensors.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    shape = (100, 200, 300)
    dim = 1
    input_np = generate_random_input(shape, np.float32)
    ms_input = ms.Tensor(input_np)
    torch_input = torch.tensor(input_np, dtype=torch.float32)
    ms_perf = softmax_forward_perf(ms_input, dim)
    expect_perf = generate_expect_forward_perf(torch_input, dim)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_softmax_perf_large(mode):
    """
    Feature: softmax forward performance on large tensors.
    Description: test softmax op performance with large tensors.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    shape = (5000, 1000)
    dim = 0
    input_np = generate_random_input(shape, np.float32)
    ms_input = ms.Tensor(input_np)
    torch_input = torch.tensor(input_np, dtype=torch.float32)
    ms_perf = softmax_forward_perf(ms_input, dim)
    expect_perf = generate_expect_forward_perf(torch_input, dim)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
