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
"""relu6 op performance test case"""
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


def relu6_forward_perf(input_tensor):
    """Get MindSpore relu6 forward performance."""
    op = mint.nn.functional.relu6
    for _ in range(1000):
        _ = op(input_tensor)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = op(input_tensor)
    _pynative_executor.sync()
    end = time.time()
    print("================shape: ", input_tensor.shape)
    print("MindSpore relu6 e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input_tensor):
    """Get PyTorch relu6 forward performance."""
    op = torch.nn.functional.relu6
    for _ in range(1000):
        _ = op(input_tensor)
    start = time.time()
    for _ in range(1000):
        _ = op(input_tensor)
    end = time.time()
    print("================shape: ", input_tensor.shape)
    print("Torch relu6 e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_relu6_perf(mode):
    """
    Feature: relu6 forward performance.
    Description: test relu6 op performance between MindSpore and PyTorch.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    shape = (10, 10, 10, 10, 10, 10)
    input_np = generate_random_input(shape, np.float32)
    ms_perf = relu6_forward_perf(ms.Tensor(input_np))
    expect_perf = generate_expect_forward_perf(torch.Tensor(input_np))
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
