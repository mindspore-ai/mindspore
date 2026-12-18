#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
""" lerp op performance test case """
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


def lerp_forward_perf(input_tensor, end_tensor, weight_tensor):
    """Get MindSpore lerp forward performance."""
    # Warm-up
    for _ in range(1000):
        _ = mint.lerp(input_tensor, end_tensor, weight_tensor)

    _pynative_executor.sync()
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = mint.lerp(input_tensor, end_tensor, weight_tensor)
    _pynative_executor.sync()
    end_time = time.time()

    return end_time - start_time


def generate_expect_lerp_forward_perf(input_tensor, end_tensor, weight_tensor):
    """Get PyTorch lerp forward performance."""
    # Warm-up
    for _ in range(1000):
        _ = torch.lerp(input_tensor, end_tensor, weight_tensor)

    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = torch.lerp(input_tensor, end_tensor, weight_tensor)
    end_time = time.time()

    return end_time - start_time


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_lerp_perf(mode):
    """
    Feature: standard forward performance for lerp.
    Description: test lerp op performance.
    Expectation: expect performance OK.
    """
    del mode

    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Generate random tensors for performance test
    np.random.seed(0)
    input_tensor = torch.randn(1000, 1000)
    end_tensor = torch.randn(1000, 1000)
    weight_tensor = torch.rand(1000, 1000)

    ms_input = ms.Tensor(input_tensor.numpy())
    ms_end = ms.Tensor(end_tensor.numpy())
    ms_weight = ms.Tensor(weight_tensor.numpy())

    ms_perf = lerp_forward_perf(ms_input, ms_end, ms_weight)
    expect_perf = generate_expect_lerp_forward_perf(input_tensor, end_tensor, weight_tensor)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_lerp_scalar_perf(mode):
    """
    Feature: standard forward performance for lerp_scalar.
    Description: test lerp_scalar op performance.
    Expectation: expect performance OK.
    """
    del mode

    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Generate random tensors for performance test
    np.random.seed(0)
    input_tensor = torch.randn(1000, 1000)
    end_tensor = torch.randn(1000, 1000)
    weight = 0.5

    ms_input = ms.Tensor(input_tensor.numpy())
    ms_end = ms.Tensor(end_tensor.numpy())

    ms_perf = lerp_forward_perf(ms_input, ms_end, weight)
    expect_perf = generate_expect_lerp_forward_perf(input_tensor, end_tensor, weight)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
