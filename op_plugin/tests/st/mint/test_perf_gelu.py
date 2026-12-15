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
"""gelu op performance test case"""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.randn(*shape).astype(dtype)


def gelu_forward_perf(input_ms, approximate):
    """get ms op forward performance"""
    # Warm-up
    for _ in range(1000):
        _ = mint.nn.functional.gelu(input_ms, approximate=approximate)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = mint.nn.functional.gelu(input_ms, approximate=approximate)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def generate_expect_forward_perf(input_pt, approximate):
    """get torch op forward performance"""
    # Warm-up
    for _ in range(1000):
        _ = torch.nn.functional.gelu(input_pt, approximate=approximate)

    start = time.time()
    for _ in range(1000):
        _ = torch.nn.functional.gelu(input_pt, approximate=approximate)
    end = time.time()

    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('approximate', ['none', 'tanh'])
def test_gelu_perf(mode, approximate):
    """
    Feature: standard forward performance.
    Description: test gelu op performance.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    shape = (100, 100, 100)
    input_np = generate_random_input(shape, np.float32)
    input_ms = ms.Tensor(input_np)
    input_pt = torch.tensor(input_np)
    ms_perf = gelu_forward_perf(input_ms, approximate)
    expect_perf = generate_expect_forward_perf(input_pt, approximate)
    print(f"MindSpore gelu({approximate}) e2e time: {ms_perf}")
    print(f"Torch gelu({approximate}) e2e time: {expect_perf}")
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
