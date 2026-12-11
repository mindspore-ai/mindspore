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
"""Performance test cases for round op."""
# pylint: disable=unused-variable
import time
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import context, mint, ops
from mindspore.common.api import _pynative_executor
from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-1000, 1000, shape).astype(dtype)


def run_ms_forward_perf(ms_input, decimals, loops):
    """Run MindSpore forward perf with sync."""
    for _ in range(20):
        _ = mint.round(ms_input, decimals=decimals)
    _pynative_executor.sync()

    start = time.time()
    for _ in range(loops):
        _ = mint.round(ms_input, decimals=decimals)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def run_torch_forward_perf(pt_input, decimals, loops):
    """Run PyTorch forward perf."""
    for _ in range(20):
        _ = torch.round(pt_input, decimals=decimals)

    start = time.time()
    for _ in range(loops):
        _ = torch.round(pt_input, decimals=decimals)
    end = time.time()
    return end - start


def run_ms_backward_perf(ms_input, decimals, loops):
    """Run MindSpore backward perf with sync."""
    grad_fn = ops.grad(lambda x, d: mint.round(x, decimals=d), (0,))
    for _ in range(20):
        _ = grad_fn(ms_input, decimals)
    _pynative_executor.sync()

    start = time.time()
    for _ in range(loops):
        _ = grad_fn(ms_input, decimals)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def run_torch_backward_perf(pt_input, decimals, loops):
    """Run PyTorch backward perf."""
    grad_output = torch.ones_like(pt_input)
    for _ in range(20):
        out = torch.round(pt_input, decimals=decimals)
        out.backward(grad_output)
        pt_input.grad.zero_()

    start = time.time()
    for _ in range(loops):
        out = torch.round(pt_input, decimals=decimals)
        out.backward(grad_output)
        pt_input.grad.zero_()
    end = time.time()
    return end - start


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_round_perf_forward_backward(mode):
    """
    Feature: Round performance test.
    Description:
      - Forward end-to-end time (minus framework noise) should be <= 1.1x PyTorch CPU.
      - Backward kernel total time should be < 1.1x PyTorch CPU.
    Expectation: performance meets thresholds.
    """
    # pylint: disable=unused-argument
    context.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")

    input_shape = (128, 256)
    decimals = 0
    loops = 200

    input_data = generate_random_input(input_shape, np.float32)
    ms_input = ms.Tensor(input_data)
    pt_input = torch.tensor(input_data, dtype=torch.float32, requires_grad=True)

    ms_forward = run_ms_forward_perf(ms_input, decimals, loops)
    pt_forward = run_torch_forward_perf(pt_input.detach(), decimals, loops)

    ms_backward = run_ms_backward_perf(ms_input, decimals, loops)
    pt_backward = run_torch_backward_perf(pt_input, decimals, loops)

    print(f"\nRound Forward Perf: MS {ms_forward:.6f}s, PT {pt_forward:.6f}s")
    print(f"Round Backward Perf: MS {ms_backward:.6f}s, PT {pt_backward:.6f}s")

    assert ms_forward - BACKGROUND_NOISE <= pt_forward * 1.1, (
        f"Forward perf regression: MS {ms_forward:.6f}s (noise {BACKGROUND_NOISE}) "
        f"vs PT {pt_forward:.6f}s"
    )
    assert ms_backward < pt_backward * 1.1, (
        f"Backward perf regression: MS {ms_backward:.6f}s vs PT {pt_backward:.6f}s"
    )
