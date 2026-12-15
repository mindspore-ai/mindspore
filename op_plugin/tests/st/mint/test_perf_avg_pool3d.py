#!/usr/bin/env python3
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
""" avg_pool3d op performance test case """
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


def avg_pool3d_forward_perf(input_tensor, kernel_size, stride=None, padding=0):
    """Get MindSpore avg_pool3d forward performance."""
    # Warm-up
    for _ in range(100):
        _ = mint.nn.functional.avg_pool3d(input_tensor, kernel_size, stride, padding)

    _pynative_executor.sync()
    start_time = time.time()
    # Performance test
    for _ in range(100):
        _ = mint.nn.functional.avg_pool3d(input_tensor, kernel_size, stride, padding)
    _pynative_executor.sync()
    end_time = time.time()

    return end_time - start_time


def generate_expect_avg_pool3d_forward_perf(input_tensor, kernel_size, stride=None, padding=0):
    """Get PyTorch avg_pool3d forward performance."""
    # Warm-up
    for _ in range(100):
        _ = torch.nn.functional.avg_pool3d(input_tensor, kernel_size, stride, padding)

    start_time = time.time()
    # Performance test
    for _ in range(100):
        _ = torch.nn.functional.avg_pool3d(input_tensor, kernel_size, stride, padding)
    end_time = time.time()

    return end_time - start_time


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_avg_pool3d_perf(mode):
    """
    Feature: standard forward performance for avg_pool3d.
    Description: test avg_pool3d op performance.
    Expectation: expect performance OK.
    """
    del mode

    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Generate random input for performance test
    np.random.seed(0)
    input_shape = (4, 64, 8, 112, 112)  # Typical CNN input size for 3D
    kernel_size = (3, 3, 3)
    stride = (2, 2, 2)
    padding = (1, 1, 1)

    input_np = np.random.randn(*input_shape).astype(np.float32)
    torch_input = torch.from_numpy(input_np)
    ms_input = ms.Tensor(input_np)

    ms_perf = avg_pool3d_forward_perf(ms_input, kernel_size, stride, padding)
    expect_perf = generate_expect_avg_pool3d_forward_perf(torch_input, kernel_size, stride, padding)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
