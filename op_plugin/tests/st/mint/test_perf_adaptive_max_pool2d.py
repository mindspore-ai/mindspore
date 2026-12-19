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
""" adaptive_max_pool2d op performance test case """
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


def adaptive_max_pool2d_forward_perf(input_tensor, output_size):
    """get ms op forward performance"""
    op = mint.nn.AdaptiveMaxPool2d(output_size)
    print("================shape: ", input_tensor.shape)

    for _ in range(1000):
        output = op(input_tensor)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(input_tensor)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input_tensor, output_size):
    """get torch op forward performance"""
    op = torch.nn.AdaptiveMaxPool2d(output_size)
    print("================shape: ", input_tensor.shape)

    for _ in range(1000):
        output = op(input_tensor)

    start = time.time()
    for _ in range(1000):
        output = op(input_tensor)
    end = time.time()

    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_adaptive_max_pool2d_perf(mode):
    """
    Feature: standard forward performance.
    Description: test adaptive_max_pool2d op performance.
    Expectation: expect performance OK.
    """
    shape = (64, 3, 224, 224)
    output_size = (112, 112)
    input_data = generate_random_input(shape, np.float32)

    ms_perf = adaptive_max_pool2d_forward_perf(ms.Tensor(input_data), output_size)
    expect_perf = generate_expect_forward_perf(torch.Tensor(input_data), output_size)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
