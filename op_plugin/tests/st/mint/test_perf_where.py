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
"""mint.where op performance test case."""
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


def generate_condition(shape):
    return (np.random.rand(*shape) > 0.5).astype(bool)


def where_forward_func(condition, input_x, other):
    return mint.where(condition, input_x, other)


def where_backward_func(condition, input_x, other):
    grad_fn = ops.grad(where_forward_func, grad_position=(1, 2))
    return grad_fn(condition, input_x, other)


def ms_forward_perf(ms_cond, ms_x, ms_other, n_iters=1000):
    """MindSpore mint.where forward performance."""
    for _ in range(n_iters):
        _ = where_forward_func(ms_cond, ms_x, ms_other)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(n_iters):
        _ = where_forward_func(ms_cond, ms_x, ms_other)
    _pynative_executor.sync()
    return time.time() - start


def ms_backward_perf(ms_cond, ms_x, ms_other, n_iters=1000):
    """MindSpore mint.where backward performance."""
    for _ in range(n_iters):
        _ = where_backward_func(ms_cond, ms_x, ms_other)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(n_iters):
        _ = where_backward_func(ms_cond, ms_x, ms_other)
    _pynative_executor.sync()
    return time.time() - start


def torch_forward_perf(pt_cond, pt_x, pt_other, n_iters=1000):
    """PyTorch torch.where forward performance."""
    for _ in range(n_iters):
        _ = torch.where(pt_cond, pt_x, pt_other)
    start = time.time()
    for _ in range(n_iters):
        _ = torch.where(pt_cond, pt_x, pt_other)
    return time.time() - start


def torch_backward_perf(pt_cond, pt_x, pt_other, n_iters=1000):
    """PyTorch torch.where backward performance."""
    for _ in range(n_iters):
        x = pt_x.clone().requires_grad_(True)
        o = pt_other.clone().requires_grad_(True)
        out = torch.where(pt_cond, x, o)
        out.sum().backward()
    start = time.time()
    for _ in range(n_iters):
        x = pt_x.clone().requires_grad_(True)
        o = pt_other.clone().requires_grad_(True)
        out = torch.where(pt_cond, x, o)
        out.sum().backward()
    return time.time() - start


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_where_perf_forward(mode):
    """
    Feature: mint.where forward performance.
    Description: MindSpore mint.where forward E2E time minus BACKGROUND_NOISE <= 1.1x pytorch_cpu.
    Expectation: Performance within 110% of PyTorch.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    np.random.seed(0)
    shape = (256, 512)
    cond_np = generate_condition(shape)
    x_np = generate_random_input(shape)
    other_np = generate_random_input(shape)
    ms_cond = ms.Tensor(cond_np, dtype=ms.bool_)
    ms_x = ms.Tensor(x_np)
    ms_other = ms.Tensor(other_np)
    pt_cond = torch.tensor(cond_np, dtype=torch.bool)
    pt_x = torch.tensor(x_np)
    pt_other = torch.tensor(other_np)
    ms_perf = ms_forward_perf(ms_cond, ms_x, ms_other)
    torch_perf = torch_forward_perf(pt_cond, pt_x, pt_other)
    assert (ms_perf - BACKGROUND_NOISE) <= torch_perf * 1.1


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_where_perf_backward(mode):
    """
    Feature: mint.where backward performance.
    Description: MindSpore mint.where backward <= 1.1x pytorch_cpu.
    Expectation: Performance within 110% of PyTorch.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    np.random.seed(0)
    shape = (256, 512)
    cond_np = generate_condition(shape)
    x_np = generate_random_input(shape)
    other_np = generate_random_input(shape)
    ms_cond = ms.Tensor(cond_np, dtype=ms.bool_)
    ms_x = ms.Tensor(x_np)
    ms_other = ms.Tensor(other_np)
    pt_cond = torch.tensor(cond_np, dtype=torch.bool)
    pt_x = torch.tensor(x_np)
    pt_other = torch.tensor(other_np)
    ms_perf = ms_backward_perf(ms_cond, ms_x, ms_other)
    torch_perf = torch_backward_perf(pt_cond, pt_x, pt_other)
    assert (ms_perf - BACKGROUND_NOISE) <= torch_perf * 1.1
