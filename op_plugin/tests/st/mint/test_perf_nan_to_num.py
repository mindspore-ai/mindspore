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
"""Performance test for nan_to_num operator."""

import time

import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor

from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE


def generate_random_input(shape, dtype):
    """Generate random input data for testing."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_input_with_special(shape, dtype):
    """Generate input with nan, posinf, neginf."""
    x = generate_random_input(shape, dtype)
    flat = x.reshape(-1)
    flat[0] = np.nan
    if flat.size > 1:
        flat[1] = np.inf
    if flat.size > 2:
        flat[2] = -np.inf
    return x


def nan_to_num_forward_perf(input_tensor, nan, posinf, neginf, warmup=200, loop=1000):
    """Get MindSpore nan_to_num forward performance."""
    for _ in range(warmup):
        _ = mint.nan_to_num(input_tensor, nan=nan, posinf=posinf, neginf=neginf)

    _pynative_executor.sync()
    start = time.perf_counter()
    for _ in range(loop):
        _ = mint.nan_to_num(input_tensor, nan=nan, posinf=posinf, neginf=neginf)
    _pynative_executor.sync()
    end = time.perf_counter()

    print(f"MindSpore nan_to_num e2e time: {end - start:.6f}s")
    return end - start


def generate_expect_forward_perf(input_tensor, nan, posinf, neginf, warmup=200, loop=1000):
    """Get PyTorch nan_to_num forward performance."""
    print(f"================shape: {input_tensor.shape}")

    for _ in range(warmup):
        _ = torch.nan_to_num(input_tensor, nan=nan, posinf=posinf, neginf=neginf)

    start = time.perf_counter()
    for _ in range(loop):
        _ = torch.nan_to_num(input_tensor, nan=nan, posinf=posinf, neginf=neginf)
    end = time.perf_counter()

    print(f"Torch nan_to_num e2e time: {end - start:.6f}s")
    return end - start


def get_torch_dtype(np_dtype):
    """Map numpy dtype to torch dtype."""
    if np_dtype == np.float32:
        return torch.float32
    if np_dtype == np.float64:
        return torch.float64
    raise ValueError(f"Unsupported dtype: {np_dtype}")


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
@pytest.mark.parametrize("shape", [(4, 16), (8, 32)])
@pytest.mark.parametrize("dtype", [np.float32])
def test_nan_to_num_perf(mode, shape, dtype):
    """
    Feature: Nan_to_num forward performance.
    Description: Benchmark nan_to_num forward performance on representative shapes in pynative mode.
    Expectation: MindSpore end-to-end forward time is within 1.1x of PyTorch after background noise deduction.
    """
    del mode
    ms.set_device("CPU")

    input_np = generate_input_with_special(shape, dtype)

    ms_perf = nan_to_num_forward_perf(ms.Tensor(input_np), 0.0, None, None)
    expect_perf = generate_expect_forward_perf(
        torch.tensor(input_np, dtype=get_torch_dtype(dtype)), 0.0, None, None
    )

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1), (
        f"MS time {ms_perf} is too slow compared to torch time {expect_perf}"
    )
