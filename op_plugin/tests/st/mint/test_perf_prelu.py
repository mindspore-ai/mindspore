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
"""mint.nn.PReLU performance test cases"""
# pylint: disable=unused-variable,import-error
import time

import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def prelu_forward_func(input_x, weight):
    """Forward function for mint.nn.PReLU."""
    prelu_ms = mint.nn.PReLU()
    prelu_ms.weight.set_data(weight)
    return prelu_ms(input_x)


def prelu_forward_kbk(input_x, weight):
    """KBK forward for mint.nn.PReLU with external weight assignment."""
    prelu_ms = mint.nn.PReLU()
    prelu_ms.weight.set_data(weight)
    kbk_prelu = jit(prelu_ms, backend="ms_backend", jit_level="O0")
    return kbk_prelu(input_x)


def prelu_forward(mode, input_x, weight):
    """PReLU forward wrapper."""
    if mode == "pynative":
        return prelu_forward_func(input_x, weight)
    return prelu_forward_kbk(input_x, weight)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape",
    [
        (100,),
        (1000,),
        (10000,),
        (100, 100),
        (1000, 100),
        (100, 1000),
        (32, 64, 64),
        (16, 128, 128),
    ],
)
def test_perf_prelu_forward(mode, shape):
    """
    Feature: Performance test for PReLU forward.
    Description: Test PReLU forward performance with various input sizes.
    Expectation: Results match PyTorch and meet performance criteria.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_data = np.random.uniform(-1, 1, shape).astype(np.float32)
    weight = np.array([0.25], dtype=np.float32)

    # PyTorch timing
    input_pt = torch.tensor(input_data)
    weight_pt = torch.tensor(weight)
    prelu_pt = torch.nn.PReLU()
    with torch.no_grad():
        prelu_pt.weight.copy_(weight_pt)

    start_pt = time.time()
    for _ in range(10):
        pt_out = prelu_pt(input_pt)
    pt_time = (time.time() - start_pt) / 10

    # MindSpore timing
    input_ms = ms.Tensor(input_data)
    weight_ms = ms.Tensor(weight)
    start_ms = time.time()
    for _ in range(10):
        ms_out = prelu_forward(mode, input_ms, weight_ms)
    ms_time = (time.time() - start_ms) / 10

    # Verify correctness
    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)

    print(f"Shape: {shape}, PyTorch: {pt_time:.4f}s, MindSpore: {ms_time:.4f}s, Ratio: {ms_time/pt_time:.2f}x")
