#!/usr/bin/env python3
# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
# either express or implied. See the License for the specific
# language governing permissions and limitations under the
# License.
# ============================================================================
""" uniform_ op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import numpy as np
import mindspore as ms
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import pytest


def generate_random_input(shape, dtype):
    """Generate random input data for performance test."""
    return np.random.randn(*shape).astype(dtype)


def uniform_forward_perf(input_data, low, high):
    """Get MindSpore uniform_ forward performance."""
    input_tensor = ms.Tensor(input_data)

    # Warm-up
    for _ in range(1000):
        _ = input_tensor.uniform_(low, high)

    _pynative_executor.sync()
    start = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_tensor.uniform_(low, high)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def generate_expect_uniform_forward_perf(input_data, low, high):
    """Get PyTorch uniform_ forward performance."""
    op = torch.Tensor.uniform_
    input_tensor = torch.Tensor(input_data)

    # Warm-up
    for _ in range(1000):
        _ = op(input_tensor, low, high)

    start = time.time()
    # Performance test
    for _ in range(1000):
        _ = op(input_tensor, low, high)
    end = time.time()

    return end - start


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_uniform__perf(mode):
    """
    Feature: standard forward performance for uniform_.
    Description: test uniform_ op performance.
    Expectation: expect performance OK.
    """
    del mode

    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (10, 10, 10, 10, 10, 10)
    input_data = generate_random_input(shape, np.float32)
    low = 0.0
    high = 1.0

    ms_perf = uniform_forward_perf(input_data, low, high)
    expect_perf = generate_expect_uniform_forward_perf(input_data, low, high)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
