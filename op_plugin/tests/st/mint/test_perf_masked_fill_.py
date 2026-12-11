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
""" masked_fill_ performance test case (inplace) """
import time
import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import jit
from tests.utils.mark_utils import arg_mark


WARMUP_RUNS = 10
TEST_RUNS = 100


def _benchmark_torch(x_np, mask_np, value):
    """Benchmark torch masked_fill_ (inplace)."""
    leaf = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    x = leaf * 1.0
    mask = torch.tensor(mask_np, dtype=torch.bool)

    for _ in range(WARMUP_RUNS):
        _ = x.masked_fill_(mask, value)

    start = time.time()
    for _ in range(TEST_RUNS):
        _ = x.masked_fill_(mask, value)
    end = time.time()

    return (end - start) / TEST_RUNS


def _benchmark_mindspore(x_np, mask_np, value):
    """Benchmark mindspore masked_fill_ (inplace)."""
    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = ms.Tensor(x_np, dtype=ms.float32)
    mask = ms.Tensor(mask_np, dtype=ms.bool_)

    def fn(inp, m, v):
        out = inp
        out = out.masked_fill_(m, v)
        return out

    jit_fn = jit(fn, backend="ms_backend", jit_level="O0")

    for _ in range(WARMUP_RUNS):
        _ = jit_fn(x, mask, value)

    start = time.time()
    for _ in range(TEST_RUNS):
        _ = jit_fn(x, mask, value)
    end = time.time()

    return (end - start) / TEST_RUNS


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("shape", [
    (32, 64, 128),
    (64, 128, 256),
    (128, 256, 512),
])
def test_perf_masked_fill_inplace(shape):
    """
    Feature: performance benchmark for masked_fill_ with scalar value.
    Description: benchmark masked_fill_ forward performance against PyTorch.
    Expectation: mindspore execution time should be within 1.1x of PyTorch.
    """
    np.random.seed(0)
    x_np = np.random.randn(*shape).astype(np.float32)
    mask_np = np.random.randn(*shape) > 0
    value = 99.0

    torch_time = _benchmark_torch(x_np, mask_np, value)
    ms_time = _benchmark_mindspore(x_np, mask_np, value)

    ratio = ms_time / torch_time
    print(f"Shape: {shape}, Torch time: {torch_time*1000:.3f}ms, "
          f"MS time: {ms_time*1000:.3f}ms, Ratio: {ratio:.3f}")

    assert ratio < 1.1, f"Performance regression detected: {ratio:.3f}x (threshold: 1.1x)"
