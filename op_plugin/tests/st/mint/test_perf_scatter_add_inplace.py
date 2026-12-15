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
"""Tensor.scatter_add_ inplace op performance test case."""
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


def scatter_add_forward_func(input_x, dim, index, src):
    input_x.scatter_add_(dim, index, src)
    return input_x


def scatter_add_backward_func(input_x, dim, index, src):
    grad_fn = ops.grad(scatter_add_forward_func, (0, 3))
    return grad_fn(input_x, dim, index, src)


def ms_forward_perf(ms_x, dim, ms_index, ms_src, n_iters=1000):
    """MindSpore Tensor.scatter_add_ forward performance."""
    for _ in range(n_iters):
        x = ms.Tensor(ms_x.asnumpy().copy())
        _ = scatter_add_forward_func(x, dim, ms_index, ms_src)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(n_iters):
        x = ms.Tensor(ms_x.asnumpy().copy())
        _ = scatter_add_forward_func(x, dim, ms_index, ms_src)
    _pynative_executor.sync()
    return time.time() - start


def torch_forward_perf(pt_x, dim, pt_index, pt_src, n_iters=1000):
    """PyTorch tensor.scatter_add_ forward performance."""
    for _ in range(n_iters):
        x = pt_x.clone()
        _ = x.scatter_add_(dim, pt_index, pt_src)
    start = time.time()
    for _ in range(n_iters):
        x = pt_x.clone()
        _ = x.scatter_add_(dim, pt_index, pt_src)
    return time.time() - start


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_scatter_add_inplace_perf_forward(mode):
    """
    Feature: Tensor.scatter_add_ forward performance.
    Description: MindSpore forward E2E time minus BACKGROUND_NOISE <= 1.1x pytorch_cpu.
    Expectation: Performance within 110% of PyTorch.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    np.random.seed(0)
    shape = (256, 64, 128)
    src_shape = (256, 32, 128)
    dim = 1
    x_np = generate_random_input(shape)
    src_np = generate_random_input(src_shape)
    index_np = np.random.randint(0, 64, size=src_shape, dtype=np.int64)
    ms_x = ms.Tensor(x_np.copy())
    ms_index = ms.Tensor(index_np, dtype=ms.int64)
    ms_src = ms.Tensor(src_np.copy())
    pt_x = torch.tensor(x_np.copy())
    pt_index = torch.tensor(index_np)
    pt_src = torch.tensor(src_np.copy())
    ms_perf = ms_forward_perf(ms_x, dim, ms_index, ms_src)
    torch_perf = torch_forward_perf(pt_x, dim, pt_index, pt_src)
    assert (ms_perf - BACKGROUND_NOISE) <= torch_perf * 1.1


def ms_backward_perf(ms_x, dim, ms_index, ms_src, n_iters=1000):
    """MindSpore Tensor.scatter_add_ backward performance."""
    for _ in range(n_iters):
        x = ms.Tensor(ms_x.asnumpy().copy())
        _ = scatter_add_backward_func(x, dim, ms_index, ms.Tensor(ms_src.asnumpy().copy()))
    _pynative_executor.sync()
    start = time.time()
    for _ in range(n_iters):
        x = ms.Tensor(ms_x.asnumpy().copy())
        _ = scatter_add_backward_func(x, dim, ms_index, ms.Tensor(ms_src.asnumpy().copy()))
    _pynative_executor.sync()
    return time.time() - start


def torch_backward_perf(pt_x, dim, pt_index, pt_src, n_iters=1000):
    """PyTorch tensor.scatter_add_ backward performance."""
    for _ in range(n_iters):
        x = pt_x.clone().requires_grad_(True)
        s = pt_src.clone().requires_grad_(True)
        out = x.scatter_add_(dim, pt_index, s)
        out.sum().backward()
    start = time.time()
    for _ in range(n_iters):
        x = pt_x.clone().requires_grad_(True)
        s = pt_src.clone().requires_grad_(True)
        out = x.scatter_add_(dim, pt_index, s)
        out.sum().backward()
    return time.time() - start


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_scatter_add_inplace_perf_backward(mode):
    """
    Feature: Tensor.scatter_add_ backward performance.
    Description: MindSpore backward E2E time minus BACKGROUND_NOISE <= 1.1x pytorch_cpu.
    Expectation: Performance within 110% of PyTorch.
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    np.random.seed(0)
    shape = (256, 64, 128)
    src_shape = (256, 32, 128)
    dim = 1
    x_np = generate_random_input(shape)
    src_np = generate_random_input(src_shape)
    index_np = np.random.randint(0, 64, size=src_shape, dtype=np.int64)
    ms_x = ms.Tensor(x_np.copy())
    ms_index = ms.Tensor(index_np, dtype=ms.int64)
    ms_src = ms.Tensor(src_np.copy())
    pt_x = torch.tensor(x_np.copy())
    pt_index = torch.tensor(index_np)
    pt_src = torch.tensor(src_np.copy())
    ms_perf = ms_backward_perf(ms_x, dim, ms_index, ms_src)
    torch_perf = torch_backward_perf(pt_x, dim, pt_index, pt_src)
    assert (ms_perf - BACKGROUND_NOISE) <= torch_perf * 1.1
