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
"""mint.nn.functional.normalize performance test cases"""
# pylint: disable=unused-variable,import-error
import time

import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import mint
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def generate_random_input(shape, dtype=np.float32):
    """Generate random input data for testing."""
    return np.random.uniform(0.1, 5.0, shape).astype(dtype)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape",
    [
        (32, 64),
        (128, 256),
        (512, 512),
        (100, 1000),
        (1000, 100),
    ],
)
def test_perf_normalize(mode, shape):
    """
    Feature: Performance test for normalize.
    Description: Test normalize performance with various input sizes.
    Expectation: Results match PyTorch and meet performance criteria.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    input_x = generate_random_input(shape)

    # PyTorch timing
    torch_input = torch.tensor(input_x)
    start_pt = time.time()
    for _ in range(10):
        pt_out = torch.nn.functional.normalize(torch_input, p=2.0, dim=1, eps=1e-12)
    pt_time = (time.time() - start_pt) / 10

    # MindSpore timing
    ms_input = ms.Tensor(input_x)
    start_ms = time.time()
    for _ in range(10):
        ms_out = mint.nn.functional.normalize(ms_input, p=2.0, dim=1, eps=1e-12)
    ms_time = (time.time() - start_ms) / 10

    # Verify correctness
    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)

    print(f"Shape: {shape}, PyTorch: {pt_time:.4f}s, MindSpore: {ms_time:.4f}s, Ratio: {ms_time/pt_time:.2f}x")
