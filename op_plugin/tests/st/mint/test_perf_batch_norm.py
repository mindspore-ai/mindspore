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
"""batch_norm op performance test case"""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import numpy as np
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import pytest


def batch_norm_forward_perf(input_tensor, weight=None, bias=None, running_mean=None, running_var=None,
                           training=False, momentum=0.1, eps=1e-5):
    """Get MindSpore batch_norm forward performance."""
    # Warm-up
    for _ in range(100):
        _ = mint.nn.functional.batch_norm(input_tensor, running_mean, running_var, weight, bias,
                                        training, momentum, eps)

    _pynative_executor.sync()
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = mint.nn.functional.batch_norm(input_tensor, running_mean, running_var, weight, bias,
                                        training, momentum, eps)
    _pynative_executor.sync()
    end_time = time.time()

    return end_time - start_time


def generate_expect_batch_norm_forward_perf(input_tensor, weight=None, bias=None, running_mean=None, running_var=None,
                                           training=False, momentum=0.1, eps=1e-5):
    """Get PyTorch batch_norm forward performance."""
    # Warm-up
    for _ in range(100):
        _ = torch.nn.functional.batch_norm(input_tensor, running_mean, running_var, weight, bias,
                                         training, momentum, eps)

    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = torch.nn.functional.batch_norm(input_tensor, running_mean, running_var, weight, bias,
                                         training, momentum, eps)
    end_time = time.time()

    return end_time - start_time


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
@pytest.mark.parametrize("training", [True, False])
def test_batch_norm_perf(mode, training):
    """
    Feature: standard forward performance for batch_norm.
    Description: test batch_norm op performance.
    Expectation: expect performance OK.
    """
    del mode

    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Generate random input for performance test
    np.random.seed(0)
    batch_size = 16
    channels = 64
    height = width = 32
    input_shape = (batch_size, channels, height, width)

    x = np.random.randn(*input_shape).astype(np.float32)
    weight = np.random.randn(channels).astype(np.float32)
    bias = np.random.randn(channels).astype(np.float32)
    running_mean = np.random.randn(channels).astype(np.float32) if training else None
    running_var = np.random.rand(channels).astype(np.float32) if training else None

    # Convert to tensors
    ms_x = ms.Tensor(x)
    ms_weight = ms.Tensor(weight) if weight is not None else None
    ms_bias = ms.Tensor(bias) if bias is not None else None
    ms_running_mean = ms.Tensor(running_mean) if running_mean is not None else None
    ms_running_var = ms.Tensor(running_var) if running_var is not None else None

    torch_x = torch.tensor(x)
    torch_weight = torch.tensor(weight) if weight is not None else None
    torch_bias = torch.tensor(bias) if bias is not None else None
    torch_running_mean = torch.tensor(running_mean) if running_mean is not None else None
    torch_running_var = torch.tensor(running_var) if running_var is not None else None

    ms_perf = batch_norm_forward_perf(ms_x, ms_weight, ms_bias, ms_running_mean, ms_running_var, training)
    expect_perf = generate_expect_batch_norm_forward_perf(torch_x, torch_weight, torch_bias,
                                                         torch_running_mean, torch_running_var, training)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
@pytest.mark.parametrize("input_shape", [(4, 32, 16, 16), (8, 64, 32, 32), (16, 128, 64, 64)])
def test_batch_norm_perf_different_shapes(mode, input_shape):
    """
    Feature: performance test for different input shapes.
    Description: test batch_norm op performance with various input shapes.
    Expectation: expect performance OK.
    """
    del mode

    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Generate random input for performance test
    np.random.seed(1)
    x = np.random.randn(*input_shape).astype(np.float32)
    weight = np.random.randn(input_shape[1]).astype(np.float32)
    bias = np.random.randn(input_shape[1]).astype(np.float32)

    # Convert to tensors
    ms_x = ms.Tensor(x)
    ms_weight = ms.Tensor(weight)
    ms_bias = ms.Tensor(bias)

    torch_x = torch.tensor(x)
    torch_weight = torch.tensor(weight)
    torch_bias = torch.tensor(bias)

    ms_perf = batch_norm_forward_perf(ms_x, ms_weight, ms_bias, None, None, False)
    expect_perf = generate_expect_batch_norm_forward_perf(torch_x, torch_weight, torch_bias, None, None, False)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
