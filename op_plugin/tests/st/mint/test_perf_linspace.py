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
""" linspace op performance test case """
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


def linspace_forward_perf(start, end, steps):
    """Get MindSpore linspace forward performance."""
    # Warm-up
    for _ in range(1000):
        _ = mint.linspace(start, end, steps)

    _pynative_executor.sync()
    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = mint.linspace(start, end, steps)
    _pynative_executor.sync()
    end_time = time.time()

    return end_time - start_time


def generate_expect_linspace_forward_perf(start, end, steps):
    """Get PyTorch linspace forward performance."""
    # Warm-up
    for _ in range(1000):
        _ = torch.linspace(start, end, steps)

    start_time = time.time()
    # Performance test
    for _ in range(1000):
        _ = torch.linspace(start, end, steps)
    end_time = time.time()

    return end_time - start_time


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_linspace_perf(mode):
    """
    Feature: standard forward performance for linspace.
    Description: test linspace op performance.
    Expectation: expect performance OK.
    """
    del mode

    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Generate random start and end for performance test
    np.random.seed(0)
    start = float(np.random.uniform(-10.0, 0.0))
    end = float(np.random.uniform(0.1, 10.0))
    steps = int(np.random.randint(100000, 200000))

    ms_perf = linspace_forward_perf(start, end, steps)
    expect_perf = generate_expect_linspace_forward_perf(start, end, steps)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
