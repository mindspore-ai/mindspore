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
"""mint.diff op performance test case"""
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
    """Generate random input data for testing."""
    return np.random.uniform(-5, 5, shape).astype(dtype)


def diff_forward_perf_ms(input_tensor, n, dim):
    """Measure MindSpore mint.diff forward e2e time."""
    print(f"MindSpore diff input shape: {input_tensor.shape}, n={n}, dim={dim}")
    for _ in range(1000):
        mint.diff(input_tensor, n, dim, None, None)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        mint.diff(input_tensor, n, dim, None, None)
    _pynative_executor.sync()
    end = time.time()
    duration = end - start
    print(f"MindSpore diff e2e time: {duration}")
    return duration


def diff_forward_perf_torch(input_tensor, n, dim):
    """Measure PyTorch torch.diff forward e2e time."""
    print(f"Torch diff input shape: {input_tensor.shape}, n={n}, dim={dim}")
    for _ in range(1000):
        torch.diff(input_tensor, n=n, dim=dim)
    start = time.time()
    for _ in range(1000):
        torch.diff(input_tensor, n=n, dim=dim)
    end = time.time()
    duration = end - start
    print(f"Torch diff e2e time: {duration}")
    return duration


def diff_backward_perf_ms(ms_x, n, dim, loops=500):
    """Measure MindSpore diff backward (sum reduction) per-iteration time."""
    grad_fn = ops.grad(
        lambda x: mint.diff(x, n, dim, None, None).sum(),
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


def diff_backward_perf_torch(pt_x, n, dim, loops=500):
    """Measure PyTorch diff backward per-iteration time."""
    for _ in range(loops):
        x = pt_x.detach().clone().requires_grad_(True)
        torch.diff(x, n=n, dim=dim).sum().backward()
    start = time.time()
    for _ in range(loops):
        x = pt_x.detach().clone().requires_grad_(True)
        torch.diff(x, n=n, dim=dim).sum().backward()
    return (time.time() - start) / loops


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_perf_diff_forward_default_dim(mode):
    """
    Feature: diff forward performance (last dimension).
    Description: Compare mint.diff with torch.diff on a large 2D tensor.
    Expectation: MS e2e time minus noise <= 1.1x PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    input_shape = (4096, 4096)
    dtype = np.float32
    n, dim = 1, -1
    x_np = generate_random_input(input_shape, dtype)
    ms_x = ms.Tensor(x_np)
    pt_x = torch.tensor(x_np)
    ms_perf = diff_forward_perf_ms(ms_x, n, dim)
    pt_perf = diff_forward_perf_torch(pt_x, n, dim)
    assert ms_perf - BACKGROUND_NOISE <= pt_perf * 1.1


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_perf_diff_forward_inner_dim(mode):
    """
    Feature: diff forward performance along dim=0.
    Description: Non-default dimension for n=2.
    Expectation: MS e2e time minus noise <= 1.1x PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    input_shape = (2048, 2048)
    dtype = np.float32
    n, dim = 2, 0
    x_np = generate_random_input(input_shape, dtype)
    ms_x = ms.Tensor(x_np)
    pt_x = torch.tensor(x_np)
    ms_perf = diff_forward_perf_ms(ms_x, n, dim)
    pt_perf = diff_forward_perf_torch(pt_x, n, dim)
    assert ms_perf - BACKGROUND_NOISE <= pt_perf * 1.1


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_perf_diff_backward(mode):
    """
    Feature: diff backward performance.
    Description: Gradient of sum(diff(x)) vs PyTorch.
    Expectation: MS backward time minus noise <= 1.1x PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    input_shape = (1024, 1024)
    dtype = np.float32
    n, dim = 1, -1
    x_np = generate_random_input(input_shape, dtype)
    ms_x = ms.Tensor(x_np)
    pt_x = torch.tensor(x_np)
    ms_perf = diff_backward_perf_ms(ms_x, n, dim)
    pt_perf = diff_backward_perf_torch(pt_x, n, dim)
    assert ms_perf - BACKGROUND_NOISE <= pt_perf * 1.1


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
@pytest.mark.parametrize("dtype", [np.float32])
def test_perf_diff_forward_dtypes(mode, dtype):
    """
    Feature: diff forward performance for float32.
    Description: Same shape as other perf cases; mint.diff aligns with supported dtypes.
    Expectation: Within 1.1x PyTorch for each dtype.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    input_shape = (1024, 1024)
    n, dim = 1, -1
    x_np = generate_random_input(input_shape, dtype)
    ms_x = ms.Tensor(x_np)
    pt_x = torch.tensor(x_np)
    ms_perf = diff_forward_perf_ms(ms_x, n, dim)
    pt_perf = diff_forward_perf_torch(pt_x, n, dim)
    assert ms_perf - BACKGROUND_NOISE <= pt_perf * 1.1
