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
"""mint.unique performance tests."""

import time

import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import mint

from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray

BACKGROUND_NOISE = 0.05
RUN_ITERS = 50
WARMUP_ITERS = 10


def generate_random_input(shape, dtype):
    """Generate random integer input with repeated values for unique perf tests."""
    return np.random.randint(0, 4096, size=shape).astype(dtype)


def unique_forward_perf(x):
    """Forward function for unique performance test."""
    return mint.unique(x, sorted=True, return_inverse=True, return_counts=True, dim=None)


def torch_unique_forward(x):
    """Torch forward reference for unique perf test."""
    return torch.unique(x, sorted=True, return_inverse=True, return_counts=True, dim=None)


def compare_outputs(ms_output, torch_output):
    """Compare unique outputs for perf smoke correctness check."""
    ms_y, ms_inverse, ms_counts = ms_output
    pt_y, pt_inverse, pt_counts = torch_output
    allclose_nparray(pt_y.detach().numpy(), ms_y.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(pt_inverse.detach().numpy(), ms_inverse.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(pt_counts.detach().numpy(), ms_counts.asnumpy(), rtol=0, atol=0, equal_nan=True)


def measure_ms_forward(ms_x):
    """Measure MindSpore unique forward latency in pynative mode."""
    for _ in range(WARMUP_ITERS):
        unique_forward_perf(ms_x)
    start = time.perf_counter()
    for _ in range(RUN_ITERS):
        unique_forward_perf(ms_x)
    end = time.perf_counter()
    return (end - start) * 1000 / RUN_ITERS


def measure_torch_forward(torch_x):
    """Measure PyTorch unique forward latency."""
    for _ in range(WARMUP_ITERS):
        torch_unique_forward(torch_x)
    start = time.perf_counter()
    for _ in range(RUN_ITERS):
        torch_unique_forward(torch_x)
    end = time.perf_counter()
    return (end - start) * 1000 / RUN_ITERS


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("shape", [(200000,), (512, 512)])
def test_perf_unique_forward(shape):
    """
    Feature: unique forward performance.
    Description: Measure unique forward latency on representative 1D and 2D int32 inputs.
    Expectation: Correctness matches torch and performance is within 1.1x torch after background noise deduction.
    """
    ms.set_device("CPU")
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x = generate_random_input(shape, np.int32)
    ms_x = ms.Tensor(x)
    torch_x = torch.tensor(x)

    output = unique_forward_perf(ms_x)
    expect = torch_unique_forward(torch_x)
    compare_outputs(output, expect)

    ms_perf = measure_ms_forward(ms_x)
    torch_perf = measure_torch_forward(torch_x)
    assert ms_perf - BACKGROUND_NOISE <= torch_perf * 1.1
