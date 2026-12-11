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
""" mint.nn.Identity operator performance test cases """
import time
import numpy as np
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
import torch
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
def test_nn_identity_perf(mode):
    """
    Feature: Performance test for mint.nn.Identity.
    Description: Compare mint.nn.Identity performance against torch.nn.Identity.
    Expectation: (ms_time - noise) <= torch_time * 1.1.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (10, 10, 10, 10, 10, 10)  # 1M elements
    x_np = np.random.randn(*shape).astype(np.float32)

    # MindSpore warmup and benchmark
    ms_x = ms.Tensor(x_np)
    identity_layer = mint.nn.Identity()

    # Warmup
    for _ in range(1000):
        _ = identity_layer(ms_x)
    _pynative_executor.sync()

    # Benchmark
    start = time.time()
    for _ in range(1000):
        _ = identity_layer(ms_x)
    _pynative_executor.sync()
    ms_perf = time.time() - start

    # PyTorch warmup and benchmark
    torch_x = torch.tensor(x_np)
    torch_identity = torch.nn.Identity()

    # Warmup
    for _ in range(1000):
        _ = torch_identity(torch_x)

    # Benchmark
    start = time.time()
    for _ in range(1000):
        _ = torch_identity(torch_x)
    torch_perf = time.time() - start

    assert ms_perf - BACKGROUND_NOISE < torch_perf * 1.1, (
        f"Performance regression: ms={ms_perf:.4f}s, torch={torch_perf:.4f}s"
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_nn_identity_perf_small_tensor(mode):
    """
    Feature: Performance test for mint.nn.Identity with small tensors.
    Description: Compare performance with small input tensors.
    Expectation: (ms_time - noise) <= torch_time * 1.1.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (10, 10)  # 100 elements
    x_np = np.random.randn(*shape).astype(np.float32)

    # MindSpore warmup and benchmark
    ms_x = ms.Tensor(x_np)
    identity_layer = mint.nn.Identity()

    # Warmup
    for _ in range(1000):
        _ = identity_layer(ms_x)
    _pynative_executor.sync()

    # Benchmark
    start = time.time()
    for _ in range(1000):
        _ = identity_layer(ms_x)
    _pynative_executor.sync()
    ms_perf = time.time() - start

    # PyTorch warmup and benchmark
    torch_x = torch.tensor(x_np)
    torch_identity = torch.nn.Identity()

    # Warmup
    for _ in range(1000):
        _ = torch_identity(torch_x)

    # Benchmark
    start = time.time()
    for _ in range(1000):
        _ = torch_identity(torch_x)
    torch_perf = time.time() - start

    assert ms_perf - BACKGROUND_NOISE < torch_perf * 1.1, (
        f"Performance regression: ms={ms_perf:.4f}s, torch={torch_perf:.4f}s"
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_nn_identity_perf_large_tensor(mode):
    """
    Feature: Performance test for mint.nn.Identity with large tensors.
    Description: Compare performance with large input tensors.
    Expectation: (ms_time - noise) <= torch_time * 1.1.
    """
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (100, 100, 100)  # 1M elements
    x_np = np.random.randn(*shape).astype(np.float32)

    # MindSpore warmup and benchmark
    ms_x = ms.Tensor(x_np)
    identity_layer = mint.nn.Identity()

    # Warmup
    for _ in range(500):
        _ = identity_layer(ms_x)
    _pynative_executor.sync()

    # Benchmark
    start = time.time()
    for _ in range(500):
        _ = identity_layer(ms_x)
    _pynative_executor.sync()
    ms_perf = time.time() - start

    # PyTorch warmup and benchmark
    torch_x = torch.tensor(x_np)
    torch_identity = torch.nn.Identity()

    # Warmup
    for _ in range(500):
        _ = torch_identity(torch_x)

    # Benchmark
    start = time.time()
    for _ in range(500):
        _ = torch_identity(torch_x)
    torch_perf = time.time() - start

    assert ms_perf - BACKGROUND_NOISE < torch_perf * 1.1, (
        f"Performance regression: ms={ms_perf:.4f}s, torch={torch_perf:.4f}s"
    )
