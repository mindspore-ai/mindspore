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
"""logsumexp performance test case"""
import time
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, context, ops
from mindspore.common.api import _pynative_executor
import torch
from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE

# Set fixed random seed for reproducibility
np.random.seed(42)

def generate_random_input(shape, dtype):
    """Generate random input data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)

def run_ms_perf(func, input_tensors, loops=1000):
    """Run MindSpore performance test with sync and noise handling."""
    # Warmup
    for _ in range(10):
        func(*input_tensors)
    _pynative_executor.sync()

    start = time.time()
    for _ in range(loops):
        func(*input_tensors)
    _pynative_executor.sync()
    end = time.time()

    return end - start

def run_torch_perf(func, input_tensors, loops=1000):
    """Run PyTorch performance test."""
    # Warmup
    for _ in range(10):
        func(*input_tensors)

    start = time.time()
    for _ in range(loops):
        func(*input_tensors)
    end = time.time()

    return end - start

@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
@pytest.mark.parametrize("dtype", [np.float32])
def test_perf_logsumexp_forward(mode, dtype):
    """
    Feature: Logsumexp Forward Performance.
    Description: Test logsumexp forward performance.
    Expectation: performance OK (less than 1.1x PyTorch after noise removal).
    """
    # pylint: disable=unused-argument
    context.set_context(mode=ms.PYNATIVE_MODE)
    shape = (128, 256, 256)
    x_np = generate_random_input(shape, dtype)

    ms_x = ms.Tensor(x_np)
    pt_x = torch.tensor(x_np)

    # MindSpore Op
    def ms_func(x):
        return mint.logsumexp(x, dim=1, keepdim=False)

    # PyTorch Op
    def pt_func(x):
        return torch.logsumexp(x, dim=1, keepdim=False)

    ms_time = run_ms_perf(ms_func, (ms_x,))
    pt_time = run_torch_perf(pt_func, (pt_x,))

    print(f"MindSpore Forward Time: {ms_time:.6f}s")
    print(f"PyTorch Forward Time: {pt_time:.6f}s")

    # Validation Standard: (MS_Time - Noise) <= 1.1 * PT_Time
    assert ms_time - BACKGROUND_NOISE <= pt_time * 1.1

@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
@pytest.mark.parametrize("dtype", [np.float32])
def test_perf_logsumexp_backward(mode, dtype):
    """
    Feature: Logsumexp Backward Performance.
    Description: Test logsumexp backward performance.
    Expectation: performance OK (less than 1.1x PyTorch).
    """
    # pylint: disable=unused-argument
    context.set_context(mode=ms.PYNATIVE_MODE)
    shape = (128, 256, 256)
    x_np = generate_random_input(shape, dtype)

    ms_x = ms.Tensor(x_np)
    ms_x.requires_grad = True

    pt_x = torch.tensor(x_np, requires_grad=True)

    # MindSpore Backward
    grad_op = ops.GradOperation(get_all=True)
    def ms_forward(x):
        return mint.logsumexp(x, dim=1, keepdim=False)

    ms_grad_func = grad_op(ms_forward)

    # PyTorch Backward
    # To benchmark pure backward, we usually include forward in the loop or pre-calculate
    # but for E2E comparison, calling .backward() inside loop is standard.
    def pt_backward_step(x):
        out = torch.logsumexp(x, dim=1, keepdim=False)
        out.backward(torch.ones_like(out))
        # Zero grad to avoid accumulation overhead affecting timing
        if x.grad is not None:
            x.grad.zero_()

    ms_time = run_ms_perf(ms_grad_func, (ms_x,))
    pt_time = run_torch_perf(pt_backward_step, (pt_x,))

    print(f"MindSpore Backward (inc. fwd) Time: {ms_time:.6f}s")
    print(f"PyTorch Backward (inc. fwd) Time: {pt_time:.6f}s")

    # Validation Standard for Backward
    assert ms_time <= pt_time * 1.1
