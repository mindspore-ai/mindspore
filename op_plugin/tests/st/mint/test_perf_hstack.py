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
""" hstack op performance test case """
import time
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import numpy as np


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.randn(*shape).astype(dtype)


def hstack_forward_perf(tensors):
    """get ms op forward performance"""
    op = mint.hstack

    # Warm-up
    for _ in range(1000):
        op(tensors)

    _pynative_executor.sync()
    start = time.time()
    # Performance test
    for _ in range(1000):
        op(tensors)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def generate_expect_forward_perf(tensors):
    """get torch op forward performance"""
    op = torch.hstack

    # Warm-up
    for _ in range(1000):
        op(tensors)

    start = time.time()
    # Performance test
    for _ in range(1000):
        op(tensors)
    end = time.time()

    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_hstack_perf():
    """
    Feature: standard forward performance.
    Description: test hstack op performance.
    Expectation: expect performance OK.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input1 = generate_random_input(shape, np.float32)
    input2 = generate_random_input(shape, np.float32)

    ms_tensors = [ms.Tensor(input1), ms.Tensor(input2)]
    pt_tensors = [torch.Tensor(input1), torch.Tensor(input2)]

    ms_perf = hstack_forward_perf(ms_tensors)
    expect_perf = generate_expect_forward_perf(pt_tensors)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_hstack_1d_perf():
    """
    Feature: 1D tensor forward performance.
    Description: test hstack op performance with 1D tensors.
    Expectation: expect performance OK.
    """
    shape = (1000000,)
    input1 = generate_random_input(shape, np.float32)
    input2 = generate_random_input(shape, np.float32)

    ms_tensors = [ms.Tensor(input1), ms.Tensor(input2)]
    pt_tensors = [torch.Tensor(input1), torch.Tensor(input2)]

    ms_perf = hstack_forward_perf(ms_tensors)
    expect_perf = generate_expect_forward_perf(pt_tensors)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
def test_hstack_many_tensors_perf():
    """
    Feature: Many tensors forward performance.
    Description: test hstack op performance with many tensors.
    Expectation: expect performance OK.
    """
    shape = (100, 100)
    inputs = [generate_random_input(shape, np.float32) for _ in range(10)]

    ms_tensors = [ms.Tensor(inp) for inp in inputs]
    pt_tensors = [torch.Tensor(inp) for inp in inputs]

    ms_perf = hstack_forward_perf(ms_tensors)
    expect_perf = generate_expect_forward_perf(pt_tensors)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
