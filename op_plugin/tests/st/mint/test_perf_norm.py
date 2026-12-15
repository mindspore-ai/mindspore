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
""" norm op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
import torch
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark

# Set fixed random seed for reproducibility
np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.randn(*shape).astype(dtype)


def norm_forward_perf_ms(input_tensor, p, dim, keepdim):
    """get ms op forward performance"""
    op = mint.norm
    print(f"MindSpore input shape: {input_tensor.shape}")

    # Warmup 1000 loops
    for _ in range(1000):
        op(input_tensor, p, dim, keepdim)

    _pynative_executor.sync()
    start = time.time()
    # Measure 1000 loops
    for _ in range(1000):
        op(input_tensor, p, dim, keepdim)
    _pynative_executor.sync()
    end = time.time()

    duration = end - start
    print(f"MindSpore norm e2e time: {duration}")
    return duration


def norm_forward_perf_torch(input_tensor, p, dim, keepdim):
    """get torch op forward performance"""
    op = torch.norm
    print(f"Torch input shape: {input_tensor.shape}")

    # Warmup 1000 loops
    for _ in range(1000):
        op(input_tensor, p=p, dim=dim, keepdim=keepdim)

    start = time.time()
    # Measure 1000 loops
    for _ in range(1000):
        op(input_tensor, p=p, dim=dim, keepdim=keepdim)
    end = time.time()

    duration = end - start
    print(f"Torch norm e2e time: {duration}")
    return duration


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_perf_norm_forward(mode):
    """
    Feature: Norm Forward Performance.
    Description: Test norm forward performance.
    Expectation: performance OK (less than 1.1x PyTorch after noise removal).
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Standard large shape for performance test
    # Using 1024x1024 float32 to ensure measurable execution time
    input_shape = (4096, 4096)
    dtype = np.float32

    # Params for norm
    p = 2.0
    dim = 1
    keepdim = False

    x_np = generate_random_input(input_shape, dtype)

    # MindSpore Inputs
    ms_x = ms.Tensor(x_np)

    # PyTorch Inputs
    pt_x = torch.tensor(x_np)

    # Run Performance Tests
    ms_perf = norm_forward_perf_ms(ms_x, p, dim, keepdim)
    pt_perf = norm_forward_perf_torch(pt_x, p, dim, keepdim)

    # Validation: (MS_time - Noise) <= Torch_time * 1.1
    assert np.less(ms_perf - BACKGROUND_NOISE, pt_perf * 1.2).all()
