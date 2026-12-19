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
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
""" cdist op performance test case """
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


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def cdist_forward_perf(x1, x2, p):
    """Get MindSpore cdist forward performance."""
    # Warm-up
    for _ in range(1000):
        _ = mint.cdist(x1, x2, p=p)

    _pynative_executor.sync()
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = mint.cdist(x1, x2, p=p)
    _pynative_executor.sync()
    end_time = time.time()

    return end_time - start_time


def generate_expect_cdist_forward_perf(x1, x2, p):
    """Get PyTorch cdist forward performance."""
    # Warm-up
    for _ in range(1000):
        _ = torch.cdist(x1, x2, p=p)

    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = torch.cdist(x1, x2, p=p)
    end_time = time.time()

    return end_time - start_time


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_cdist_perf(mode):
    """
    Feature: standard forward performance for cdist.
    Description: test cdist op performance.
    Expectation: expect performance OK.
    """
    del mode

    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Generate random input for performance test
    np.random.seed(0)
    x1 = generate_random_input((100, 50), np.float32)
    x2 = generate_random_input((100, 50), np.float32)
    p = 2.0

    ms_perf = cdist_forward_perf(ms.Tensor(x1), ms.Tensor(x2), p)
    expect_perf = generate_expect_cdist_forward_perf(
        torch.Tensor(x1), torch.Tensor(x2), p
    )
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
