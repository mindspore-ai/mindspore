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
"""std op performance test case"""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, ops
from mindspore.common.api import _pynative_executor
import torch
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark

np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.randn(*shape).astype(dtype)


def std_forward_perf_ms(input_tensor, dim, correction, keepdim):
    """Get MindSpore std forward performance."""
    op = mint.std
    print(f"MindSpore std input shape: {input_tensor.shape}")

    for _ in range(1000):
        op(input_tensor, dim=dim, correction=correction, keepdim=keepdim)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        op(input_tensor, dim=dim, correction=correction, keepdim=keepdim)
    _pynative_executor.sync()
    end = time.time()

    duration = end - start
    print(f"MindSpore std e2e time: {duration}")
    return duration


def std_forward_perf_torch(input_tensor, dim, correction, keepdim):
    """Get PyTorch std forward performance."""
    op = torch.std
    print(f"Torch std input shape: {input_tensor.shape}")

    for _ in range(1000):
        op(input_tensor, dim=dim, correction=correction, keepdim=keepdim)

    start = time.time()
    for _ in range(1000):
        op(input_tensor, dim=dim, correction=correction, keepdim=keepdim)
    end = time.time()

    duration = end - start
    print(f"Torch std e2e time: {duration}")
    return duration


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_perf_std_forward(mode):
    """
    Feature: Std Forward Performance.
    Description: Test std forward performance vs PyTorch.
    Expectation: Performance OK (MS_time - noise <= Torch_time * 1.1).
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    input_shape = (4096, 4096)
    dtype = np.float32
    dim = 1
    correction = 1
    keepdim = False
    x_np = generate_random_input(input_shape, dtype)
    ms_x = ms.Tensor(x_np)
    pt_x = torch.tensor(x_np)
    ms_perf = std_forward_perf_ms(ms_x, dim, correction, keepdim)
    pt_perf = std_forward_perf_torch(pt_x, dim, correction, keepdim)
    assert ms_perf - BACKGROUND_NOISE <= pt_perf * 1.1


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_perf_std_forward_reduce_all(mode):
    """
    Feature: Std Forward Performance (dim=None, reduce all).
    Description: Test std forward performance when reducing all dimensions.
    Expectation: Performance OK (MS_time - noise <= Torch_time * 1.1).
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    input_shape = (1024, 1024)
    dtype = np.float32
    dim = None
    correction = 1
    keepdim = False
    x_np = generate_random_input(input_shape, dtype)
    ms_x = ms.Tensor(x_np)
    pt_x = torch.tensor(x_np)
    ms_perf = std_forward_perf_ms(ms_x, dim, correction, keepdim)
    pt_perf = std_forward_perf_torch(pt_x, dim, correction, keepdim)
    assert ms_perf - BACKGROUND_NOISE <= pt_perf * 1.1


def std_backward_perf_ms(ms_x, dim, correction, keepdim, loops=500):
    """Measure MindSpore std backward performance (forward+backward cycle)."""
    grad_fn = ops.grad(
        lambda x: mint.std(x, dim=dim, correction=correction, keepdim=keepdim).sum(),
        (0,),
    )
    for _ in range(loops):
        _ = grad_fn(ms_x)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(loops):
        _ = grad_fn(ms_x)
    _pynative_executor.sync()
    return (time.time() - start) / loops


def std_backward_perf_torch(pt_x, dim, correction, keepdim, loops=500):
    """Measure PyTorch std backward performance (forward+backward cycle)."""
    for _ in range(loops):
        x = pt_x.detach().clone().requires_grad_(True)
        torch.std(x, dim=dim, correction=correction, keepdim=keepdim).sum().backward()
    start = time.time()
    for _ in range(loops):
        x = pt_x.detach().clone().requires_grad_(True)
        torch.std(x, dim=dim, correction=correction, keepdim=keepdim).sum().backward()
    return (time.time() - start) / loops


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_perf_std_backward(mode):
    """
    Feature: Std Backward Performance.
    Description: Test std backward performance vs PyTorch (SKILL: < 1.1x pytorch_cpu).
    Expectation: MS_backward - noise <= Torch_backward * 1.1.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    input_shape = (256, 256)
    dtype = np.float32
    dim = 1
    correction = 1
    keepdim = False
    x_np = generate_random_input(input_shape, dtype)
    ms_x = ms.Tensor(x_np)
    pt_x = torch.tensor(x_np)
    ms_perf = std_backward_perf_ms(ms_x, dim, correction, keepdim)
    pt_perf = std_backward_perf_torch(pt_x, dim, correction, keepdim)
    assert ms_perf - BACKGROUND_NOISE <= pt_perf * 1.1
