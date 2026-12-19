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
"""repeat_interleave op performance test case."""
import time

import numpy as np
import torch

import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor

from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-2, 2, shape).astype(dtype)


def ms_perf_repeat_interleave(input_tensor, repeats, dim=None, output_size=None):
    """Measure MindSpore repeat_interleave forward performance."""
    for _ in range(500):
        mint.repeat_interleave(input_tensor, repeats, dim=dim, output_size=output_size)
    _pynative_executor.sync()

    start = time.time()
    for _ in range(500):
        mint.repeat_interleave(input_tensor, repeats, dim=dim, output_size=output_size)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def torch_perf_repeat_interleave(input_tensor, repeats, dim=None, output_size=None):
    """Measure PyTorch repeat_interleave forward performance."""
    for _ in range(500):
        torch.repeat_interleave(input_tensor, repeats=repeats, dim=dim, output_size=output_size)

    start = time.time()
    for _ in range(500):
        torch.repeat_interleave(input_tensor, repeats=repeats, dim=dim, output_size=output_size)
    end = time.time()
    return end - start


def ms_perf_repeat_interleave_backward(input_tensor, repeats, dim=None, output_size=None):
    """Measure MindSpore repeat_interleave backward performance."""
    def forward_sum(inp, rep, axis, size):
        return mint.repeat_interleave(inp, rep, dim=axis, output_size=size).sum()

    grad_func = ms.ops.grad(forward_sum, (0,))
    for _ in range(500):
        grad_func(input_tensor, repeats, dim, output_size)
    _pynative_executor.sync()

    start = time.time()
    for _ in range(500):
        grad_func(input_tensor, repeats, dim, output_size)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def torch_perf_repeat_interleave_backward(input_tensor, repeats, dim=None, output_size=None):
    """Measure PyTorch repeat_interleave backward performance."""
    for _ in range(500):
        x = input_tensor.detach().clone().requires_grad_(True)
        torch.repeat_interleave(x, repeats=repeats, dim=dim, output_size=output_size).sum().backward()

    start = time.time()
    for _ in range(500):
        x = input_tensor.detach().clone().requires_grad_(True)
        torch.repeat_interleave(x, repeats=repeats, dim=dim, output_size=output_size).sum().backward()
    end = time.time()
    return end - start


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
def test_repeat_interleave_perf_scalar_repeats():
    """
    Feature: scalar repeats forward performance.
    Description: compare MindSpore and PyTorch in scalar repeats case.
    Expectation: MindSpore e2e time - noise <= torch * 1.1.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    input_np = generate_random_input((64, 128), np.float32)
    ms_perf = ms_perf_repeat_interleave(ms.Tensor(input_np), repeats=2, dim=1)
    torch_perf = torch_perf_repeat_interleave(torch.tensor(input_np), repeats=2, dim=1)
    assert ms_perf - BACKGROUND_NOISE <= torch_perf * 1.1


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
def test_repeat_interleave_perf_tensor_repeats():
    """
    Feature: tensor repeats forward performance.
    Description: compare MindSpore and PyTorch in tensor repeats case.
    Expectation: MindSpore e2e time - noise <= torch * 1.1.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    input_np = generate_random_input((64, 128), np.float32)
    repeats_np = np.full((128,), 2, dtype=np.int64)
    ms_perf = ms_perf_repeat_interleave(
        ms.Tensor(input_np), repeats=ms.Tensor(repeats_np), dim=1, output_size=256
    )
    torch_perf = torch_perf_repeat_interleave(
        torch.tensor(input_np), repeats=torch.tensor(repeats_np), dim=1, output_size=256
    )
    assert ms_perf - BACKGROUND_NOISE <= torch_perf * 1.1


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
def test_repeat_interleave_perf_flatten():
    """
    Feature: flatten forward performance.
    Description: compare MindSpore and PyTorch when dim=None.
    Expectation: MindSpore e2e time - noise <= torch * 1.1.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    input_np = generate_random_input((64, 64), np.float32)
    ms_perf = ms_perf_repeat_interleave(ms.Tensor(input_np), repeats=2, dim=None)
    torch_perf = torch_perf_repeat_interleave(torch.tensor(input_np), repeats=2, dim=None)
    assert ms_perf - BACKGROUND_NOISE <= torch_perf * 1.1


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
def test_repeat_interleave_perf_non_contiguous():
    """
    Feature: non-contiguous forward performance.
    Description: compare MindSpore and PyTorch on non-contiguous input.
    Expectation: MindSpore e2e time - noise <= torch * 1.1.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    input_np = generate_random_input((32, 64, 16), np.float32)
    ms_input = mint.transpose(ms.Tensor(input_np), 0, 1)
    torch_input = torch.tensor(input_np).transpose(0, 1)
    repeats_np = np.full((32,), 2, dtype=np.int64)
    ms_perf = ms_perf_repeat_interleave(ms_input, repeats=ms.Tensor(repeats_np), dim=1, output_size=64)
    torch_perf = torch_perf_repeat_interleave(torch_input, repeats=torch.tensor(repeats_np), dim=1, output_size=64)
    assert ms_perf - BACKGROUND_NOISE <= torch_perf * 1.1


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
def test_repeat_interleave_perf_backward_scalar_repeats():
    """
    Feature: scalar repeats backward performance.
    Description: compare MindSpore and PyTorch backward performance in scalar repeats case.
    Expectation: MindSpore backward time <= torch * 1.1.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    input_np = generate_random_input((64, 128), np.float32)
    ms_perf = ms_perf_repeat_interleave_backward(ms.Tensor(input_np), repeats=2, dim=1)
    torch_perf = torch_perf_repeat_interleave_backward(torch.tensor(input_np), repeats=2, dim=1)
    assert ms_perf <= torch_perf * 1.1


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
def test_repeat_interleave_perf_backward_tensor_repeats():
    """
    Feature: tensor repeats backward performance.
    Description: compare MindSpore and PyTorch backward performance in tensor repeats case.
    Expectation: MindSpore backward time <= torch * 1.1.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    input_np = generate_random_input((64, 128), np.float32)
    repeats_np = np.full((128,), 2, dtype=np.int64)
    ms_perf = ms_perf_repeat_interleave_backward(
        ms.Tensor(input_np), repeats=ms.Tensor(repeats_np), dim=1, output_size=256
    )
    torch_perf = torch_perf_repeat_interleave_backward(
        torch.tensor(input_np), repeats=torch.tensor(repeats_np), dim=1, output_size=256
    )
    assert ms_perf <= torch_perf * 1.1
