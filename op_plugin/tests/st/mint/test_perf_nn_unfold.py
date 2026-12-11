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
""" mint.nn.functional.unfold performance test cases """
# pylint: disable=unused-variable,import-error
import time
import numpy as np
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
import torch
import torch.nn.functional as F
import pytest
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark


np.random.seed(42)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_nn_unfold_perf_small(mode):
    """
    Feature: Performance test for mint.nn.functional.unfold with small tensor.
    Description: Compare performance between MindSpore and PyTorch.
    Expectation: MindSpore performance within acceptable range of PyTorch.
    """
    _ = mode  # parametrized but not used in body
    ms.set_device("CPU")
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (4, 32, 32, 32)
    x_np = np.random.randn(*shape).astype(np.float32)
    kernel_size = 3

    # MindSpore warmup and benchmark
    ms_x = ms.Tensor(x_np)
    for _ in range(100):
        _ = mint.nn.functional.unfold(ms_x, kernel_size=kernel_size)
    _pynative_executor.sync()

    start = time.time()
    for _ in range(1000):
        _ = mint.nn.functional.unfold(ms_x, kernel_size=kernel_size)
    _pynative_executor.sync()
    ms_perf = time.time() - start

    # PyTorch warmup and benchmark
    torch_x = torch.tensor(x_np)
    for _ in range(100):
        _ = F.unfold(torch_x, kernel_size=kernel_size)

    start = time.time()
    for _ in range(1000):
        _ = F.unfold(torch_x, kernel_size=kernel_size)
    torch_perf = time.time() - start

    assert ms_perf - BACKGROUND_NOISE < torch_perf * 1.1


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_nn_unfold_perf_large(mode):
    """
    Feature: Performance test for mint.nn.functional.unfold with large tensor.
    Description: Compare performance between MindSpore and PyTorch.
    Expectation: MindSpore performance within acceptable range of PyTorch.
    """
    _ = mode  # parametrized but not used in body
    ms.set_device("CPU")
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (8, 64, 64, 64)
    x_np = np.random.randn(*shape).astype(np.float32)
    kernel_size = 5

    # MindSpore warmup and benchmark
    ms_x = ms.Tensor(x_np)
    for _ in range(50):
        _ = mint.nn.functional.unfold(ms_x, kernel_size=kernel_size, stride=2, padding=2)
    _pynative_executor.sync()

    start = time.time()
    for _ in range(500):
        _ = mint.nn.functional.unfold(ms_x, kernel_size=kernel_size, stride=2, padding=2)
    _pynative_executor.sync()
    ms_perf = time.time() - start

    # PyTorch warmup and benchmark
    torch_x = torch.tensor(x_np)
    for _ in range(50):
        _ = F.unfold(torch_x, kernel_size=kernel_size, stride=2, padding=2)

    start = time.time()
    for _ in range(500):
        _ = F.unfold(torch_x, kernel_size=kernel_size, stride=2, padding=2)
    torch_perf = time.time() - start

    assert ms_perf - BACKGROUND_NOISE < torch_perf * 1.1


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_nn_unfold_perf_typical(mode):
    """
    Feature: Performance test for mint.nn.functional.unfold with typical CNN shape.
    Description: Compare performance between MindSpore and PyTorch with typical image size.
    Expectation: MindSpore performance within acceptable range of PyTorch.
    """
    _ = mode  # parametrized but not used in body
    ms.set_device("CPU")
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Typical CNN input shape (batch, channels, height, width)
    shape = (16, 3, 224, 224)
    x_np = np.random.randn(*shape).astype(np.float32)
    kernel_size = 7

    # MindSpore warmup and benchmark
    ms_x = ms.Tensor(x_np)
    for _ in range(20):
        _ = mint.nn.functional.unfold(ms_x, kernel_size=kernel_size, stride=2, padding=3)
    _pynative_executor.sync()

    start = time.time()
    for _ in range(100):
        _ = mint.nn.functional.unfold(ms_x, kernel_size=kernel_size, stride=2, padding=3)
    _pynative_executor.sync()
    ms_perf = time.time() - start

    # PyTorch warmup and benchmark
    torch_x = torch.tensor(x_np)
    for _ in range(20):
        _ = F.unfold(torch_x, kernel_size=kernel_size, stride=2, padding=3)

    start = time.time()
    for _ in range(100):
        _ = F.unfold(torch_x, kernel_size=kernel_size, stride=2, padding=3)
    torch_perf = time.time() - start

    assert ms_perf - BACKGROUND_NOISE < torch_perf * 1.1
