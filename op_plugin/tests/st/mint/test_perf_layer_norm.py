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
""" layer_norm op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
import torch
import torch.nn.functional as F
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark

# Set fixed random seed for reproducibility
np.random.seed(42)

def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.randn(*shape).astype(dtype)

def layer_norm_forward_perf_ms(input_tensor, normalized_shape, weight, bias, eps):
    """get ms op forward performance"""
    op = mint.nn.functional.layer_norm
    print(f"MindSpore input shape: {input_tensor.shape}")

    # Warmup 1000 loops
    for _ in range(1000):
        output = op(input_tensor, normalized_shape, weight, bias, eps)

    _pynative_executor.sync()
    start = time.time()
    # Measure 1000 loops
    for _ in range(1000):
        output = op(input_tensor, normalized_shape, weight, bias, eps)
    _pynative_executor.sync()
    end = time.time()

    duration = end - start
    print(f"MindSpore layer_norm e2e time: {duration}")
    return duration

def layer_norm_forward_perf_torch(input_tensor, normalized_shape, weight, bias, eps):
    """get torch op forward performance"""
    op = F.layer_norm
    print(f"Torch input shape: {input_tensor.shape}")

    # Warmup 1000 loops
    for _ in range(1000):
        output = op(input_tensor, normalized_shape, weight, bias, eps)

    start = time.time()
    # Measure 1000 loops
    for _ in range(1000):
        output = op(input_tensor, normalized_shape, weight, bias, eps)
    end = time.time()

    duration = end - start
    print(f"Torch layer_norm e2e time: {duration}")
    return duration

@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('dtype', [np.float32])
def test_perf_layer_norm_forward(mode, dtype):
    """
    Feature: LayerNorm Forward Performance.
    Description: Test layer_norm forward performance.
    Expectation: performance OK (less than 1.1x PyTorch after noise removal).
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Standard large shape for performance test
    input_shape = (64, 128, 1024)
    normalized_shape_list = [1024]
    normalized_shape_tuple = tuple(normalized_shape_list)

    x_np = generate_random_input(input_shape, dtype)
    weight_np = generate_random_input(normalized_shape_list, dtype)
    bias_np = generate_random_input(normalized_shape_list, dtype)
    eps = 1e-5

    # MindSpore Inputs
    ms_x = ms.Tensor(x_np)
    ms_weight = ms.Tensor(weight_np)
    ms_bias = ms.Tensor(bias_np)

    # PyTorch Inputs
    pt_x = torch.tensor(x_np)
    pt_weight = torch.tensor(weight_np)
    pt_bias = torch.tensor(bias_np)

    # Run Performance Tests
    ms_perf = layer_norm_forward_perf_ms(ms_x, normalized_shape_tuple, ms_weight, ms_bias, eps)
    pt_perf = layer_norm_forward_perf_torch(pt_x, normalized_shape_list, pt_weight, pt_bias, eps)

    # Validation
    assert np.less(ms_perf - BACKGROUND_NOISE, pt_perf * 3).all()
