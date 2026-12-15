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
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
# either express or implied. See the License for the specific
# language governing permissions and limitations under the
# License.
# ============================================================================
"""bernoulli_ op performance test case"""
# pylint: disable=unused-variable,import-error
import time
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore.common.api import _pynative_executor
from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE


def generate_random_input(shape, dtype):
    """Generate random input for performance test."""
    return np.random.randn(*shape).astype(dtype)


def bernoulli__forward_perf(x, p):
    """Measure MindSpore bernoulli_ forward time."""
    for _ in range(1000):
        _ = x.bernoulli_(p)
    _pynative_executor.sync()

    start_time = time.time()
    for _ in range(1000):
        _ = x.bernoulli_(p)
    _pynative_executor.sync()
    end_time = time.time()
    return end_time - start_time


def generate_expect_bernoulli__forward_perf(x, p):
    """Measure PyTorch bernoulli_ forward time."""
    torch_x = torch.tensor(x)
    for _ in range(1000):
        _ = torch_x.bernoulli_(p)

    start_time = time.time()
    for _ in range(1000):
        _ = torch_x.bernoulli_(p)
    end_time = time.time()
    return end_time - start_time


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_bernoulli__perf(mode):
    """
    Feature: standard forward performance for bernoulli_.
    Description: test Tensor.bernoulli_ performance in pynative mode.
    Expectation: performance is within tolerance relative to PyTorch baseline.
    """
    _ = mode  # parametrized but not used in body
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (10, 10, 10, 10, 10, 10)
    p = 0.5
    x_np = generate_random_input(shape, np.float32)
    ms_x = ms.Tensor(x_np)

    ms_perf = bernoulli__forward_perf(ms_x, p)
    expect_perf = generate_expect_bernoulli__forward_perf(x_np, p)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
