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
""" logical_or op performance test case """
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


def generate_random_input(shape):
    """Generate random boolean input data for testing"""
    return np.random.choice([False, True], shape, [0.5, 0.5])


def logical_or_forward_perf(input, other):
    """get ms op forward performance"""
    op = mint.logical_or
    print("================shape: ", input.shape)

    for _ in range(1000):
        _ = op(input, other)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = op(input, other)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input, other):
    """get torch op forward performance"""
    op = torch.logical_or
    print("================shape: ", input.shape)

    for _ in range(1000):
        _ = op(input, other)

    start = time.time()
    for _ in range(1000):
        _ = op(input, other)
    end = time.time()

    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_logical_or_perf(mode):
    """
    Feature: standard forward performance.
    Description: test logical_or op performance.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Use a reasonably large shape to measure performance, similar to test_ceil_perf.
    shape = (10, 10, 10, 10, 10, 10)
    x = generate_random_input(shape)
    other = generate_random_input(shape)

    ms_perf = logical_or_forward_perf(ms.Tensor(x), ms.Tensor(other))
    expect_perf = generate_expect_forward_perf(torch.Tensor(x), torch.Tensor(other))
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
