# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# ============================================================================
""" expm1 op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import mindspore as ms
from mindspore import mint
import torch
import numpy as np
import pytest
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)


def expm1_forward_perf(ms_input):
    """Get MindSpore expm1 op forward performance"""
    op = mint.expm1
    # Warmup
    for _ in range(100):
        output = op(ms_input)

    start = time.time()
    for _ in range(1000):
        output = op(ms_input)
    end = time.time()
    print(f"MindSpore expm1 e2e time: {end - start:.6f}s")
    return end - start


def generate_expect_forward_perf(torch_input):
    """Get PyTorch expm1 op forward performance"""
    op = torch.expm1
    # Warmup
    for _ in range(100):
        output = op(torch_input)

    start = time.time()
    for _ in range(1000):
        output = op(torch_input)
    end = time.time()
    print(f"Torch expm1 e2e time: {end - start:.6f}s")
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('shape', [
    (10, 10, 10),
    (20, 20, 20),
    (50, 10, 10),
])
def test_expm1_perf(mode, shape):
    """
    Feature: standard forward performance.
    Description: test expm1 op performance for various input sizes.
    Expectation: MindSpore performance comparable to PyTorch.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Only CPU supported dtypes
    dtype = np.float32
    input_np = generate_random_input(shape, dtype)

    # Create MindSpore Tensor safely
    try:
        ms_input = ms.Tensor(input_np, dtype=ms.float32)
    except TypeError:
        pytest.skip(f"CPU does not support expm1 for dtype {dtype}")

    torch_input = torch.tensor(input_np, dtype=torch.float32)

    ms_perf = expm1_forward_perf(ms_input)
    torch_perf = generate_expect_forward_perf(torch_input)

    # Allow 50% tolerance due to environment noise
    assert ms_perf - BACKGROUND_NOISE < torch_perf * 1.1
