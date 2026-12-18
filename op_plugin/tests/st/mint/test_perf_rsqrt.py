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
""" rsqrt op performance test case """

import time

import mindspore as ms
import numpy as np
import pytest
import torch
from mindspore import mint, ops
from mindspore.common.api import _pynative_executor

from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE


def generate_random_input(shape, dtype):
    """Generate positive random input data for rsqrt performance tests."""
    return np.random.uniform(0.1, 10.0, shape).astype(dtype)


def rsqrt_forward_perf(input_tensor):
    """Measure MindSpore rsqrt forward end-to-end performance."""
    op = mint.rsqrt
    for _ in range(1000):
        _ = op(input_tensor)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = op(input_tensor)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def generate_expect_forward_perf(input_tensor):
    """Measure PyTorch rsqrt forward end-to-end performance."""
    op = torch.rsqrt
    for _ in range(1000):
        _ = op(input_tensor)
    start = time.time()
    for _ in range(1000):
        _ = op(input_tensor)
    end = time.time()
    return end - start


def rsqrt_backward_perf(input_tensor):
    """Measure MindSpore rsqrt backward end-to-end performance."""
    grad_op = ops.GradOperation(get_all=True)

    def ms_forward(x):
        return mint.rsqrt(x)

    ms_grad_func = grad_op(ms_forward)
    for _ in range(1000):
        _ = ms_grad_func(input_tensor)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = ms_grad_func(input_tensor)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def generate_expect_backward_perf(input_tensor):
    """Measure PyTorch rsqrt backward end-to-end performance."""
    for _ in range(1000):
        out = torch.rsqrt(input_tensor)
        out.backward(torch.ones_like(out))
        if input_tensor.grad is not None:
            input_tensor.grad.zero_()
    start = time.time()
    for _ in range(1000):
        out = torch.rsqrt(input_tensor)
        out.backward(torch.ones_like(out))
        if input_tensor.grad is not None:
            input_tensor.grad.zero_()
    end = time.time()
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_rsqrt_perf(mode):
    """
    Feature: rsqrt forward performance.
    Description: Test rsqrt forward performance between MindSpore and PyTorch on CPU.
    Expectation: MindSpore forward performance is within 110% of PyTorch after noise removal.
    """
    # pylint: disable=unused-argument
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    shape = (10, 10, 10, 10, 10, 10)
    input_tensor = generate_random_input(shape, np.float32)
    ms_perf = rsqrt_forward_perf(ms.Tensor(input_tensor))
    expect_perf = generate_expect_forward_perf(torch.tensor(input_tensor, dtype=torch.float32))
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_rsqrt_backward_perf(mode):
    """
    Feature: rsqrt backward performance.
    Description: Test rsqrt backward performance between MindSpore and PyTorch on CPU.
    Expectation: MindSpore backward performance is within 110% of PyTorch after noise removal.
    """
    # pylint: disable=unused-argument
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    shape = (10, 10, 10, 10, 10, 10)
    input_tensor = generate_random_input(shape, np.float32)
    ms_perf = rsqrt_backward_perf(ms.Tensor(input_tensor))
    expect_perf = generate_expect_backward_perf(torch.tensor(input_tensor, dtype=torch.float32, requires_grad=True))
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
