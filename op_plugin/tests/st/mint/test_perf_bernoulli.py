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
""" bernoulli op performance test case """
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


def generate_random_prob(shape, dtype):
    """Generate random probability input data in [0, 1]."""
    return np.random.rand(*shape).astype(dtype)


def bernoulli_forward_perf(x):
    """Get MindSpore bernoulli forward performance."""
    # Warm-up
    for _ in range(1000):
        _ = mint.bernoulli(x)

    _pynative_executor.sync()
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = mint.bernoulli(x)
    _pynative_executor.sync()
    end_time = time.time()

    return end_time - start_time


def generate_expect_bernoulli_forward_perf(x):
    """Get PyTorch bernoulli forward performance."""
    torch_x = torch.from_numpy(x)

    # Warm-up
    for _ in range(1000):
        _ = torch.bernoulli(torch_x)

    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = torch.bernoulli(torch_x)
    end_time = time.time()

    return end_time - start_time


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_bernoulli_perf(mode):
    """
    Feature: standard forward performance for bernoulli.
    Description: test bernoulli op performance.
    Expectation: expect performance OK.
    """
    del mode

    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Generate random probability tensor for performance test
    shape = (10, 10, 10, 10, 10, 10)
    dtype = np.float32
    x_np = generate_random_prob(shape, dtype)
    ms_x = ms.Tensor(x_np)

    ms_perf = bernoulli_forward_perf(ms_x)
    expect_perf = generate_expect_bernoulli_forward_perf(x_np)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
