# Copyright 2025 Huawei Technologies Co., Ltd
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
""" empty_like op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import numpy as np
import pytest


def generate_random_input(shape):
    """Generate test data."""
    return np.random.uniform(-1, 1, shape)


def empty_like_forward_perf(x):
    """Measure end-to-end time of mint.empty_like on CPU for given input."""
    op = mint.empty_like

    for _ in range(1000):
        _ = op(x)

    _pynative_executor.sync()
    start_time = time.time()
    for _ in range(1000):
        _ = op(x)
    _pynative_executor.sync()
    end_time = time.time()

    print(f"MindSpore {op} e2e time: ", (end_time - start_time))
    return end_time - start_time


def generate_expect_forward_perf(x):
    """Measure end-to-end time of torch.empty_like as performance reference."""
    op = torch.empty_like

    for _ in range(1000):
        _ = op(x)

    start_time = time.time()
    for _ in range(1000):
        _ = op(x)
    end_time = time.time()

    print(f"Torch {op} e2e time: ", end_time - start_time)
    return end_time - start_time


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_empty_like_perf(mode):
    """
    Feature: Performance comparison test for empty_like.
    Description: Compare MindSpore mint.empty_like with torch.empty_like.
    Expectation: MindSpore time (minus noise) within 110% of reference.
    """
    shape = (30, 10, 10, 10, 10, 10)
    input = generate_random_input(shape)
    ms_perf = empty_like_forward_perf(ms.Tensor(input))
    expect_perf = generate_expect_forward_perf(torch.Tensor(input))
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
