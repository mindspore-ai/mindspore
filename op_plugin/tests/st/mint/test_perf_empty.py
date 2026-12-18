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
""" empty op performance test case """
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


def empty_forward_perf(size, dtype):
    """Measure end-to-end time of mint.empty on CPU with given size and dtype."""
    op = mint.empty

    for _ in range(1000):
        _ = op(size, dtype=dtype)

    _pynative_executor.sync()
    start_time = time.time()
    for _ in range(1000):
        _ = op(size, dtype=dtype)
    _pynative_executor.sync()
    end_time = time.time()

    print(f"MindSpore {op} e2e time: ", (end_time - start_time))
    return end_time - start_time


def generate_expect_forward_perf(size, dtype):
    """Measure end-to-end time of torch.empty as performance reference."""
    op = torch.empty

    for _ in range(1000):
        _ = op(size, dtype=dtype)

    start_time = time.time()
    for _ in range(1000):
        _ = op(size, dtype=dtype)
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
def test_empty_perf(mode):
    """
    Feature: Performance comparison test for empty.
    Description: Compare MindSpore mint.empty with torch.empty.
    Expectation: MindSpore time (minus noise) within 110% of reference.
    """
    size = (1024, 1024)
    ms_perf = empty_forward_perf(size, dtype=ms.float32)
    expect_perf = generate_expect_forward_perf(size, dtype=torch.float32)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
