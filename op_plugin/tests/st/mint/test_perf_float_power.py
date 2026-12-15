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
"""mint.float_power op performance test case"""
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


def generate_random_positive(shape, dtype=np.float32):
    """Positive random data for float_power."""
    return np.random.uniform(0.5, 2.0, size=shape).astype(dtype)


def float_power_forward_perf_ms(x, y):
    """Measure MindSpore mint.float_power forward e2e time."""
    print(f"MindSpore float_power shapes: {x.shape}, {y.shape}")
    for _ in range(1000):
        mint.float_power(x, y)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        mint.float_power(x, y)
    _pynative_executor.sync()
    elapsed = time.time() - start
    print(f"MindSpore float_power e2e time: {elapsed}")
    return elapsed


def float_power_forward_perf_torch(x, y):
    """Measure PyTorch torch.float_power forward e2e time."""
    print(f"Torch float_power shapes: {x.shape}, {y.shape}")
    for _ in range(1000):
        torch.float_power(x, y)
    start = time.time()
    for _ in range(1000):
        torch.float_power(x, y)
    end = time.time()
    elapsed = end - start
    print(f"Torch float_power e2e time: {elapsed}")
    return elapsed


def float_power_backward_perf_ms(ms_x, ms_y, loops=500):
    """Measure MindSpore float_power backward (sum reduction) per-iteration time."""
    grad_fn = ops.grad(
        lambda a, b: mint.float_power(a, b).sum(),
        (0, 1),
    )
    for _ in range(loops):
        _ = grad_fn(ms_x, ms_y)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(loops):
        _ = grad_fn(ms_x, ms_y)
    _pynative_executor.sync()
    return (time.time() - start) / loops


def float_power_backward_perf_torch(pt_x, pt_y, loops=500):
    """Measure PyTorch float_power backward per-iteration time."""
    for _ in range(loops):
        x = pt_x.detach().clone().requires_grad_(True)
        y = pt_y.detach().clone().requires_grad_(True)
        torch.float_power(x, y).sum().backward()
    start = time.time()
    for _ in range(loops):
        x = pt_x.detach().clone().requires_grad_(True)
        y = pt_y.detach().clone().requires_grad_(True)
        torch.float_power(x, y).sum().backward()
    return (time.time() - start) / loops


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_perf_float_power_forward_tensor_tensor(mode):
    """
    Feature: float_power forward performance (two tensors).
    Description: Large same-shape tensors.
    Expectation: MS e2e minus noise <= 1.1x PyTorch CPU.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    shape = (2048, 2048)
    x_np = generate_random_positive(shape)
    y_np = generate_random_positive(shape)
    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    pt_x = torch.tensor(x_np)
    pt_y = torch.tensor(y_np)
    ms_perf = float_power_forward_perf_ms(ms_x, ms_y)
    pt_perf = float_power_forward_perf_torch(pt_x, pt_y)
    assert ms_perf - BACKGROUND_NOISE <= pt_perf * 1.1


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_perf_float_power_forward_broadcast(mode):
    """
    Feature: float_power forward with broadcast shapes.
    Description: Measure e2e forward time for broadcast inputs (512,1,512) and (1,512,512).
    Expectation: MS e2e minus noise <= 1.1x PyTorch CPU.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x_np = generate_random_positive((512, 1, 512))
    y_np = generate_random_positive((1, 512, 512))
    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    pt_x = torch.tensor(x_np)
    pt_y = torch.tensor(y_np)
    ms_perf = float_power_forward_perf_ms(ms_x, ms_y)
    pt_perf = float_power_forward_perf_torch(pt_x, pt_y)
    assert ms_perf - BACKGROUND_NOISE <= pt_perf * 1.1


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_perf_float_power_backward(mode):
    """
    Feature: float_power backward performance.
    Description: Measure average backward time on shape (1024, 1024) against torch baseline.
    Expectation: MS backward minus noise <= 1.1x PyTorch CPU.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    shape = (1024, 1024)
    x_np = generate_random_positive(shape)
    y_np = generate_random_positive(shape)
    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    pt_x = torch.tensor(x_np)
    pt_y = torch.tensor(y_np)
    ms_perf = float_power_backward_perf_ms(ms_x, ms_y)
    pt_perf = float_power_backward_perf_torch(pt_x, pt_y)
    assert ms_perf - BACKGROUND_NOISE <= pt_perf * 1.1


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
@pytest.mark.parametrize("dtype", [np.float32])
def test_perf_float_power_forward_dtype(mode, dtype):
    """
    Feature: float_power forward performance for float32.
    Description: Benchmark float32 forward e2e on shape (1024, 1024) with identical random inputs.
    Expectation: Within 1.1x PyTorch CPU.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    shape = (1024, 1024)
    x_np = generate_random_positive(shape, dtype)
    y_np = generate_random_positive(shape, dtype)
    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    pt_x = torch.tensor(x_np)
    pt_y = torch.tensor(y_np)
    ms_perf = float_power_forward_perf_ms(ms_x, ms_y)
    pt_perf = float_power_forward_perf_torch(pt_x, pt_y)
    assert ms_perf - BACKGROUND_NOISE <= pt_perf * 1.1
