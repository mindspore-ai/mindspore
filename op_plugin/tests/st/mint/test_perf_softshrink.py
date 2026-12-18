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

"""softshrink op performance test case"""
import time

import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import jit, mint, ops
from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def softshrink_forward_func(input_data, lambd):
    """MindSpore softshrink forward function."""
    return mint.nn.functional.softshrink(input_data, lambd=lambd)


def softshrink_backward_func(input_data, lambd):
    """MindSpore softshrink backward function."""

    def forward(forward_input):
        return mint.nn.functional.softshrink(forward_input, lambd=lambd)

    return ops.grad(forward, (0,))(input_data)


KBK_SOFTSHRINK_FORWARD = jit(softshrink_forward_func, backend="ms_backend", jit_level="O0")
KBK_SOFTSHRINK_BACKWARD = jit(softshrink_backward_func, backend="ms_backend", jit_level="O0")


def set_mode(mode):
    """Set running mode."""
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def softshrink_forward(mode, input_data, lambd):
    """Forward wrapper for pynative and KBK."""
    if mode == "pynative":
        return softshrink_forward_func(input_data, lambd)
    return KBK_SOFTSHRINK_FORWARD(input_data, lambd)


def softshrink_backward(mode, input_data, lambd):
    """Backward wrapper for pynative and KBK."""
    if mode == "pynative":
        return softshrink_backward_func(input_data, lambd)
    return KBK_SOFTSHRINK_BACKWARD(input_data, lambd)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape,lambd", [
    ((4, 4), 0.5),
    ((32, 32), 0.5),
    ((128, 128), 0.5),
    ((16, 32, 32), 0.5),
    ((8, 3, 32, 32), 0.5),
    ((256, 256), 1.0),
])
def test_perf_softshrink_forward(mode, shape, lambd):
    """
    Feature: Softshrink forward performance.
    Description: Compare forward runtime of MindSpore and PyTorch for multiple shapes.
    Expectation: MindSpore time (minus framework noise) is no more than 1.1x PyTorch.
    """
    set_mode(mode)
    input_np = np.random.uniform(-1, 1, shape).astype(np.float32)

    pt_x = torch.tensor(input_np, dtype=torch.float32)
    for _ in range(5):
        pt_out = torch.nn.functional.softshrink(pt_x, lambd=lambd)
    start_pt = time.time()
    for _ in range(10):
        pt_out = torch.nn.functional.softshrink(pt_x, lambd=lambd)
    pt_time = (time.time() - start_pt) / 10

    ms_x = ms.Tensor(input_np)
    for _ in range(5):
        ms_out = softshrink_forward(mode, ms_x, lambd)
    start_ms = time.time()
    for _ in range(10):
        ms_out = softshrink_forward(mode, ms_x, lambd)
    ms_time = (time.time() - start_ms) / 10

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    assert np.less(ms_time - BACKGROUND_NOISE, pt_time * 1.1).all(), (
        f"softshrink forward perf regression: ms={ms_time}, torch={pt_time}, shape={shape}, mode={mode}"
    )


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape,lambd", [
    ((4, 4), 0.5),
    ((32, 32), 0.5),
    ((128, 128), 1.0),
])
def test_perf_softshrink_backward(mode, shape, lambd):
    """
    Feature: Softshrink backward performance.
    Description: Compare backward runtime of MindSpore and PyTorch for multiple shapes.
    Expectation: MindSpore backward time (minus framework noise) is no more than 1.1x PyTorch.
    """
    set_mode(mode)
    input_np = np.random.uniform(-1, 1, shape).astype(np.float32)

    for _ in range(5):
        pt_x = torch.tensor(input_np, dtype=torch.float32, requires_grad=True)
        pt_out = torch.nn.functional.softshrink(pt_x, lambd=lambd)
        pt_out.backward(torch.ones_like(pt_out))
    start_pt = time.time()
    for _ in range(10):
        pt_x = torch.tensor(input_np, dtype=torch.float32, requires_grad=True)
        pt_out = torch.nn.functional.softshrink(pt_x, lambd=lambd)
        pt_out.backward(torch.ones_like(pt_out))
    pt_time = (time.time() - start_pt) / 10

    for _ in range(5):
        ms_x = ms.Tensor(input_np)
        ms_x.requires_grad = True
        ms_grad = softshrink_backward(mode, ms_x, lambd)
    start_ms = time.time()
    for _ in range(10):
        ms_x = ms.Tensor(input_np)
        ms_x.requires_grad = True
        ms_grad = softshrink_backward(mode, ms_x, lambd)
    ms_time = (time.time() - start_ms) / 10

    allclose_nparray(pt_x.grad.detach().numpy(), ms_grad.asnumpy(), rtol=0, atol=0)
    assert np.less(ms_time - BACKGROUND_NOISE, pt_time * 1.1).all(), (
        f"softshrink backward perf regression: ms={ms_time}, torch={pt_time}, shape={shape}, mode={mode}"
    )
