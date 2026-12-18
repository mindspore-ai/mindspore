# Copyright 2024 Huawei Technologies Co., Ltd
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
""" arange op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import numpy as np
import pytest


def arange_forward_perf(start, end, step):
    """Measure MindSpore mint.arange forward performance (end-to-end)."""
    op = mint.arange

    for _ in range(1000):
        output = op(start, end, step)

    _pynative_executor.sync()
    start_time = time.time()
    for _ in range(1000):
        output = op(start, end, step)
    _pynative_executor.sync()
    end_time = time.time()

    print(f"MindSpore {op} e2e time: ", (end_time-start_time))
    return end_time-start_time


def generate_expect_forward_perf(start, end, step):
    """Measure PyTorch torch.arange forward performance (end-to-end)."""

    op = torch.arange

    for _ in range(1000):
        output = op(start, end, step)

    start_time = time.time()
    for _ in range(1000):
        output = op(start, end, step)
    end_time = time.time()

    print(f"Torch {op} e2e time: ", end_time-start_time)
    return end_time-start_time


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='unessential',
)
@pytest.mark.parametrize('mode', ['pynative'])
def test_arange_perf(mode):
    """
    Feature: Performance comparison test for arange.
    Description:
      - Execute MindSpore `mint.arange` in PyNative mode repeatedly and
        measure end-to-end time.
      - Use PyTorch `torch.arange` as the reference with the same
        procedure.
      - Verify MindSpore time (minus background noise) is within 110% of
        the reference time.
    Expectation: expect performance OK.
    """
    # Configure start, end and step
    start = 100.5
    end = 10500.9
    step = 3.3
    ms_perf = arange_forward_perf(start, end, step)
    expect_perf = generate_expect_forward_perf(start, end, step)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
