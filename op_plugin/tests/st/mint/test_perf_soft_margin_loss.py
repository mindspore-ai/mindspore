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
""" soft_margin_loss op performance test case """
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
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_target(shape, dtype):
    """Generate target data (usually 1 or -1)."""
    return np.random.choice([-1.0, 1.0], size=shape).astype(dtype)


def soft_margin_loss_forward_perf(input_x, target):
    """get ms op forward performance"""
    op = mint.nn.functional.soft_margin_loss
    print("================shape: ", input_x.shape)

    # Warmup
    for _ in range(1000):
        output = op(input_x, target)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(input_x, target)
    _pynative_executor.sync()
    end = time.time()

    ms_cost = end - start
    print(f"MindSpore soft_margin_loss e2e time: {ms_cost} s")
    return ms_cost


def generate_expect_forward_perf(input_x, target):
    """get torch op forward performance"""
    op = torch.nn.functional.soft_margin_loss
    print("================shape: ", input_x.shape)

    # Warmup
    for _ in range(1000):
        output = op(input_x, target)

    start = time.time()
    for _ in range(1000):
        output = op(input_x, target)
    end = time.time()

    torch_cost = end - start
    print(f"Torch soft_margin_loss e2e time: {torch_cost} s")
    return torch_cost


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_soft_margin_loss_perf(mode):
    """
    Feature: standard forward performance.
    Description: test soft_margin_loss op performance.
    Expectation: expect performance OK.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    shape = (128, 128, 64)
    dtype = np.float32

    np_input = generate_random_input(shape, dtype)
    np_target = generate_target(shape, dtype)

    ms_input = ms.Tensor(np_input)
    ms_target = ms.Tensor(np_target)

    torch_input = torch.tensor(np_input)
    torch_target = torch.tensor(np_target)

    ms_perf = soft_margin_loss_forward_perf(ms_input, ms_target)
    expect_perf = generate_expect_forward_perf(torch_input, torch_target)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
