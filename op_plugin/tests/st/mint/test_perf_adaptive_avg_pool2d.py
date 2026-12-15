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
"""adaptive_avg_pool2d op performance test case."""

import time

import mindspore as ms
import numpy as np
import pytest
import torch
import torch.nn.functional as F_pt
from mindspore import mint, ops
from mindspore.common.api import _pynative_executor

from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.randn(*shape).astype(dtype)


def adaptive_avg_pool2d_forward_perf(input_ms, output_size):
    """Measure MindSpore adaptive_avg_pool2d forward performance."""
    for _ in range(1000):
        _ = mint.nn.functional.adaptive_avg_pool2d(input_ms, output_size)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = mint.nn.functional.adaptive_avg_pool2d(input_ms, output_size)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def generate_expect_forward_perf(input_pt, output_size):
    """Measure PyTorch adaptive_avg_pool2d forward performance."""
    for _ in range(1000):
        _ = F_pt.adaptive_avg_pool2d(input_pt, output_size)
    start = time.time()
    for _ in range(1000):
        _ = F_pt.adaptive_avg_pool2d(input_pt, output_size)
    end = time.time()
    return end - start


def adaptive_avg_pool2d_backward_perf(input_ms, output_size):
    """Measure MindSpore adaptive_avg_pool2d backward performance."""
    grad_op = ops.GradOperation(get_all=True)

    def ms_forward(x):
        return mint.nn.functional.adaptive_avg_pool2d(x, output_size)
    ms_grad_func = grad_op(ms_forward)
    for _ in range(1000):
        _ = ms_grad_func(input_ms)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = ms_grad_func(input_ms)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def generate_expect_backward_perf(input_pt, output_size):
    """Measure PyTorch adaptive_avg_pool2d backward performance."""
    for _ in range(1000):
        out = F_pt.adaptive_avg_pool2d(input_pt, output_size)
        out.backward(torch.ones_like(out))
        if input_pt.grad is not None:
            input_pt.grad.zero_()
    start = time.time()
    for _ in range(1000):
        out = F_pt.adaptive_avg_pool2d(input_pt, output_size)
        out.backward(torch.ones_like(out))
        if input_pt.grad is not None:
            input_pt.grad.zero_()
    end = time.time()
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_adaptive_avg_pool2d_perf(mode):
    """
    Feature: standard forward performance.
    Description: test adaptive_avg_pool2d op performance.
    Expectation: expect performance OK.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    shape = (64, 3, 224, 224)
    output_size = (112, 112)
    input_np = generate_random_input(shape, np.float32)
    ms_perf = adaptive_avg_pool2d_forward_perf(ms.Tensor(input_np), output_size)
    expect_perf = generate_expect_forward_perf(torch.Tensor(input_np), output_size)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_adaptive_avg_pool2d_backward_perf(mode):
    """
    Feature: standard backward performance.
    Description: test adaptive_avg_pool2d backward performance.
    Expectation: backward performance is within 110% of torch.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    shape = (64, 3, 224, 224)
    output_size = (112, 112)
    input_np = generate_random_input(shape, np.float32)
    ms_perf = adaptive_avg_pool2d_backward_perf(ms.Tensor(input_np), output_size)
    expect_perf = generate_expect_backward_perf(torch.tensor(input_np, dtype=torch.float32, requires_grad=True),
                                                output_size)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
