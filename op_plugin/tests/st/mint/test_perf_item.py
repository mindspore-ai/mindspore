#!/usr/bin/env python3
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
""" tensor item op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import numpy as np
import mindspore as ms
from mindspore import mint, jit
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import pytest


def item_forward_perf(input_tensor):
    """Get MindSpore tensor.item performance."""
    # Warm-up
    for _ in range(1000):
        _ = mint.item(input_tensor)

    _pynative_executor.sync()
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = mint.item(input_tensor)
    _pynative_executor.sync()
    end_time = time.time()

    return end_time - start_time


def item_forward_perf_torch(input_tensor):
    """Get PyTorch tensor.item performance."""
    # Warm-up
    for _ in range(1000):
        _ = input_tensor.item()

    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_tensor.item()
    end_time = time.time()

    return end_time - start_time


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_item_perf(mode):
    """
    Feature: standard forward performance for tensor.item.
    Description: test tensor.item op performance.
    Expectation: expect performance OK.
    """
    del mode

    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Test with different dtypes
    for ms_dtype, torch_dtype, dtype_name in [
        (ms.float32, torch.float32, "float32"),
        (ms.float64, torch.float64, "float64"),
        (ms.int32, torch.int32, "int32"),
        (ms.int64, torch.int64, "int64"),
    ]:
        # Create single element tensor
        np.random.seed(0)
        input_np = np.random.randn(1).astype(
            np.float32 if ms_dtype == ms.float32 else
            np.float64 if ms_dtype == ms.float64 else
            np.int32 if ms_dtype == ms.int32 else np.int64
        )

        torch_input = torch.tensor(input_np, dtype=torch_dtype)
        ms_input = ms.Tensor(input_np, dtype=ms_dtype)

        ms_perf = item_forward_perf(ms_input)
        expect_perf = item_forward_perf_torch(torch_input)

        # item() is a simple operation, performance should be comparable
        # Use a slightly larger threshold due to Python-C++ boundary overhead
        assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.2).all(), \
            f"item() performance regression for {dtype_name}: ms={ms_perf}, torch={expect_perf}"


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_item_perf_graph_mode(mode):
    """
    Feature: graph mode performance for tensor.item.
    Description: test tensor.item op performance in graph mode.
    Expectation: expect performance OK after JIT compilation.
    """
    del mode

    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Create single element tensor
    np.random.seed(0)
    input_np = np.random.randn(1).astype(np.float32)

    ms_input = ms.Tensor(input_np, dtype=ms.float32)

    # Warm-up with JIT compilation
    @jit(backend="ms_backend", jit_level="O0")
    def fn(inp):
        return mint.item(inp)

    # Trigger compilation
    _ = fn(ms_input)

    _pynative_executor.sync()
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = fn(ms_input)
    _pynative_executor.sync()
    end_time = time.time()

    ms_perf = end_time - start_time

    # Compare with PyTorch
    torch_input = torch.tensor(input_np, dtype=torch.float32)
    expect_perf = item_forward_perf_torch(torch_input)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.2).all(), \
        f"item() graph mode performance regression: ms={ms_perf}, torch={expect_perf}"
