#!/usr/bin/env python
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
"""mint.nn.CrossEntropyLoss performance test case"""
# pylint: disable=unused-variable
import time
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, context
from mindspore.common.api import _pynative_executor
import torch
from torch import nn
from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE


np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate random input data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def run_ms_perf(func, input_tensors, loops=200):
    """Run MindSpore performance test with sync and noise handling."""
    for _ in range(20):
        func(*input_tensors)
    _pynative_executor.sync()

    start = time.time()
    for _ in range(loops):
        func(*input_tensors)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def run_torch_perf(func, input_tensors, loops=200):
    """Run PyTorch performance test."""
    for _ in range(20):
        func(*input_tensors)

    start = time.time()
    for _ in range(loops):
        func(*input_tensors)
    end = time.time()

    return end - start


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_perf_nn_cross_entropy_loss_forward(mode):
    """
    Feature: CrossEntropyLoss Forward Performance.
    Description: Test CrossEntropyLoss forward performance.
    Expectation: performance OK (less than 1.1x PyTorch after noise removal).
    """
    # pylint: disable=unused-argument
    context.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")
    batch, classes = 128, 1000
    x_np = generate_random_input((batch, classes), np.float32)
    target_np = np.random.randint(0, classes, (batch,)).astype(np.int64)

    ms_x = ms.Tensor(x_np)
    ms_t = ms.Tensor(target_np, dtype=ms.int64)
    pt_x = torch.tensor(x_np, dtype=torch.float32)
    pt_t = torch.tensor(target_np, dtype=torch.int64)

    ms_loss = mint.nn.CrossEntropyLoss(reduction="mean")
    pt_loss = nn.CrossEntropyLoss(reduction="mean")

    def ms_func(x, t):
        return ms_loss(x, t)

    def pt_func(x, t):
        return pt_loss(x, t)

    ms_time = run_ms_perf(ms_func, (ms_x, ms_t))
    pt_time = run_torch_perf(pt_func, (pt_x, pt_t))

    print(f"MindSpore CrossEntropyLoss Forward Time: {ms_time:.6f}s")
    print(f"PyTorch CrossEntropyLoss Forward Time: {pt_time:.6f}s")

    assert ms_time - BACKGROUND_NOISE <= pt_time * 1.1
