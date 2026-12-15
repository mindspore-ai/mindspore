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
"""trace op performance test case."""

import time
import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import context, mint
from mindspore.common.api import _pynative_executor

from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE


def generate_random_input(shape, dtype):
    """Generate random input data for trace performance tests."""
    return np.random.uniform(-2.0, 2.0, shape).astype(dtype)


def trace_forward_perf(ms_input, loop):
    """Get MindSpore trace forward performance."""
    for _ in range(20):
        _ = mint.trace(ms_input)
    _pynative_executor.sync()

    start = time.time()
    for _ in range(loop):
        _ = mint.trace(ms_input)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def generate_expect_forward_perf(torch_input, loop):
    """Get torch trace forward performance."""
    for _ in range(20):
        _ = torch.trace(torch_input)

    start = time.time()
    for _ in range(loop):
        _ = torch.trace(torch_input)
    end = time.time()
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_trace_perf(mode):
    """
    Feature: standard forward performance.
    Description: test trace op performance.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    del mode
    context.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")
    input_np = generate_random_input((512, 512), np.float32)
    loop = 1000

    ms_forward = trace_forward_perf(ms.Tensor(input_np), loop)
    torch_forward = generate_expect_forward_perf(torch.tensor(input_np), loop)

    assert np.less(ms_forward - BACKGROUND_NOISE, torch_forward * 1.1).all()
