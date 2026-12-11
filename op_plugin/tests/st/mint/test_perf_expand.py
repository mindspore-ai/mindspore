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
"""Tensor.expand(size) op performance test case."""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613

import time
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import ops
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark


def generate_random_input(shape, dtype=np.float32):
    return np.random.uniform(-10, 10, shape).astype(dtype)


def _ms_expand_impl(x, shape):
    size = ms.Tensor(np.array(shape), ms.int32)
    return x.expand(size)


def expand_forward_func(x, shape):
    return _ms_expand_impl(x, shape)


def expand_backward_func(x, shape):
    grad_fn = ops.grad(_ms_expand_impl, (0,))
    return grad_fn(x, shape)


def ms_forward_perf(ms_x, shape, n_iters=1000):
    """MindSpore Tensor.expand forward performance."""
    for _ in range(n_iters):
        _ = expand_forward_func(ms_x, shape)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(n_iters):
        _ = expand_forward_func(ms_x, shape)
    _pynative_executor.sync()
    return time.time() - start


def ms_backward_perf(ms_x, shape, n_iters=1000):
    """MindSpore Tensor.expand backward performance."""
    for _ in range(n_iters):
        _ = expand_backward_func(ms_x, shape)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(n_iters):
        _ = expand_backward_func(ms_x, shape)
    _pynative_executor.sync()
    return time.time() - start


def torch_forward_perf(pt_x, shape, n_iters=1000):
    """PyTorch tensor.expand forward performance."""
    for _ in range(n_iters):
        _ = pt_x.expand(*shape)
    start = time.time()
    for _ in range(n_iters):
        _ = pt_x.expand(*shape)
    return time.time() - start


def torch_backward_perf(pt_x, shape, n_iters=1000):
    """PyTorch tensor.expand backward performance."""
    for _ in range(n_iters):
        x = pt_x.clone().requires_grad_(True)
        out = x.expand(*shape)
        out.sum().backward()
    start = time.time()
    for _ in range(n_iters):
        x = pt_x.clone().requires_grad_(True)
        out = x.expand(*shape)
        out.sum().backward()
    return time.time() - start


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_expand_perf_forward(mode):
    """
    Feature: Tensor.expand forward performance.
    Description: MindSpore forward E2E time minus BACKGROUND_NOISE <= 1.1x pytorch_cpu.
    Expectation: Performance within 110% of PyTorch.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    np.random.seed(0)
    x_np = generate_random_input((256, 1, 512))
    shape = (256, 64, 512)
    ms_x = ms.Tensor(x_np)
    pt_x = torch.tensor(x_np)
    ms_perf = ms_forward_perf(ms_x, shape)
    torch_perf = torch_forward_perf(pt_x, shape)
    assert (ms_perf - BACKGROUND_NOISE) <= torch_perf * 1.1


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_expand_perf_backward(mode):
    """
    Feature: Tensor.expand backward performance.
    Description: MindSpore backward <= 1.1x pytorch_cpu.
    Expectation: Performance within 110% of PyTorch.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    np.random.seed(0)
    x_np = generate_random_input((256, 1, 512))
    shape = (256, 64, 512)
    ms_x = ms.Tensor(x_np)
    pt_x = torch.tensor(x_np)
    ms_perf = ms_backward_perf(ms_x, shape)
    torch_perf = torch_backward_perf(pt_x, shape)
    assert (ms_perf - BACKGROUND_NOISE) <= torch_perf * 1.1
