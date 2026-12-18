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
""" mean op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
import torch
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    """Generate random input data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def mean_forward_perf(input):
    """Get mindspore op forward performance."""
    op = mint.mean

    for _ in range(1000):
        output = op(input)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(input)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input):
    """Get torch op forward performance."""
    op = torch.mean
    print("================shape: ", input.shape)

    for _ in range(1000):
        output = op(input)

    start = time.time()
    for _ in range(1000):
        output = op(input)
    end = time.time()

    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_mean_perf(mode):
    """
    Feature: Performance test
    Description: Test mean performance with high-dim tensors
    Expectation: MS time <= Torch time * 1.5 + Noise
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (10, 10, 10, 10, 10, 10)
    input = generate_random_input(shape, np.float32)

    ms_perf = mean_forward_perf(ms.Tensor(input))
    expect_perf = generate_expect_forward_perf(torch.Tensor(input))

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.5).all()
