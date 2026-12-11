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
"""trunc op performance test case."""

import time

import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import mint

from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray

BACKGROUND_NOISE = 0.05
RUN_ITERS = 100
WARMUP_ITERS = 10


def generate_random_input(shape, dtype):
    """Generate random input for trunc perf tests."""
    return np.random.uniform(-10, 10, shape).astype(dtype)


def trunc_forward_perf(x):
    """Forward function for trunc performance test."""
    return mint.trunc(x)


def generate_expect_forward_output(x):
    """Generate expected torch forward output."""
    return torch.trunc(x)


def measure_ms_forward(ms_x):
    """Measure MindSpore trunc forward latency in pynative mode."""
    for _ in range(WARMUP_ITERS):
        trunc_forward_perf(ms_x)
    start = time.perf_counter()
    for _ in range(RUN_ITERS):
        trunc_forward_perf(ms_x)
    end = time.perf_counter()
    return (end - start) * 1000 / RUN_ITERS


def measure_torch_forward(torch_x):
    """Measure PyTorch trunc forward latency."""
    for _ in range(WARMUP_ITERS):
        torch.trunc(torch_x)
    start = time.perf_counter()
    for _ in range(RUN_ITERS):
        torch.trunc(torch_x)
    end = time.perf_counter()
    return (end - start) * 1000 / RUN_ITERS


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("shape", [(4096, 4096)])
def test_perf_trunc_forward(shape):
    """
    Feature: trunc forward performance.
    Description: Measure trunc forward latency on representative 2D float32 input.
    Expectation: Correctness matches torch and performance is within 1.1x torch after background noise deduction.
    """
    ms.set_device("CPU")
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x = generate_random_input(shape, np.float32)
    ms_x = ms.Tensor(x)
    torch_x = torch.tensor(x)

    expect = generate_expect_forward_output(torch_x)
    output = trunc_forward_perf(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    ms_perf = measure_ms_forward(ms_x)
    torch_perf = measure_torch_forward(torch_x)
    assert ms_perf - BACKGROUND_NOISE <= torch_perf * 1.1
