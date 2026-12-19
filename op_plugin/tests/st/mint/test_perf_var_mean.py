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
"""var_mean op performance test case."""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613

import time
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import mint, ops
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark


def generate_random_input(shape, dtype=np.float32):
    return np.random.uniform(-10, 10, shape).astype(dtype)


def var_mean_forward_func(x, dim=None, correction=1, keepdim=False):
    return mint.var_mean(x, dim, correction=correction, keepdim=keepdim)


def var_mean_backward_func(x, dim=None, correction=1, keepdim=False):
    return ops.grad(var_mean_forward_func, (0,))(x, dim, correction, keepdim)


def var_mean_forward_perf(ms_x, dim, correction, keepdim, n_iters=1000):
    """Get MindSpore var_mean forward performance."""
    for _ in range(n_iters):
        _ = var_mean_forward_func(ms_x, dim, correction, keepdim)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(n_iters):
        _ = var_mean_forward_func(ms_x, dim, correction, keepdim)
    _pynative_executor.sync()
    return time.time() - start


def var_mean_backward_perf(ms_x, dim, correction, keepdim, n_iters=1000):
    """Get MindSpore var_mean backward performance."""
    for _ in range(n_iters):
        _ = var_mean_backward_func(ms_x, dim, correction, keepdim)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(n_iters):
        _ = var_mean_backward_func(ms_x, dim, correction, keepdim)
    _pynative_executor.sync()
    return time.time() - start


def torch_forward_perf(torch_x, dim, correction, keepdim, n_iters=1000):
    """Get PyTorch var_mean forward performance."""
    for _ in range(n_iters):
        _ = torch.var_mean(torch_x, dim=dim, correction=correction, keepdim=keepdim)
    start = time.time()
    for _ in range(n_iters):
        _ = torch.var_mean(torch_x, dim=dim, correction=correction, keepdim=keepdim)
    return time.time() - start


def torch_backward_perf(torch_x, dim, correction, keepdim, n_iters=1000):
    """Get PyTorch var_mean backward performance."""
    for _ in range(n_iters):
        t = torch_x.clone().requires_grad_(True)
        var, mean = torch.var_mean(t, dim=dim, correction=correction, keepdim=keepdim)
        (var.sum() + mean.sum()).backward()
    start = time.time()
    for _ in range(n_iters):
        t = torch_x.clone().requires_grad_(True)
        var, mean = torch.var_mean(t, dim=dim, correction=correction, keepdim=keepdim)
        (var.sum() + mean.sum()).backward()
    return time.time() - start


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_var_mean_perf_forward(mode):
    """
    Feature: var_mean forward performance.
    Description: MindSpore var_mean forward E2E time minus BACKGROUND_NOISE <= 1.1x pytorch_cpu.
    Expectation: Performance within 110% of PyTorch.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    np.random.seed(0)
    shape = (256, 512)
    dim = 1
    correction = 1
    keepdim = False
    x = generate_random_input(shape)
    ms_x = ms.Tensor(x)
    torch_x = torch.tensor(x)
    ms_perf = var_mean_forward_perf(ms_x, dim, correction, keepdim)
    torch_perf = torch_forward_perf(torch_x, dim, correction, keepdim)
    assert (ms_perf - BACKGROUND_NOISE) <= torch_perf * 1.1


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_var_mean_perf_backward(mode):
    """
    Feature: var_mean backward performance.
    Description: MindSpore var_mean backward kernel time <= 1.1x pytorch_cpu.
    Expectation: Performance within 110% of PyTorch.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    np.random.seed(0)
    shape = (256, 512)
    dim = 1
    correction = 1
    keepdim = False
    x = generate_random_input(shape)
    ms_x = ms.Tensor(x)
    torch_x = torch.tensor(x)
    ms_perf = var_mean_backward_perf(ms_x, dim, correction, keepdim)
    torch_perf = torch_backward_perf(torch_x, dim, correction, keepdim)
    assert (ms_perf - BACKGROUND_NOISE) <= torch_perf * 1.1
