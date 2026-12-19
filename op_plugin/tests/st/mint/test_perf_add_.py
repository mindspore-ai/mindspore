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
"""add_ op performance test case"""
# pylint: disable=unused-variable,import-error
import time
import mindspore as ms
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import numpy as np
import pytest


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.randn(*shape).astype(dtype)


def add_forward_perf(input1, input2, alpha):
    """Get ms op forward performance."""
    for _ in range(1000):
        _ = input1.add_(input2, alpha=alpha)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = input1.add_(input2, alpha=alpha)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def generate_expect_forward_perf(input1, input2, alpha):
    """Get torch op forward performance."""
    for _ in range(1000):
        _ = input1.add_(input2, alpha=alpha)

    start = time.time()
    for _ in range(1000):
        _ = input1.add_(input2, alpha=alpha)
    end = time.time()
    return end - start


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_perf_add__basic(mode):
    """
    Feature: standard forward performance.
    Description: test add_ op performance.
    Expectation: expect performance OK.
    """
    del mode
    shape = (10, 10, 10, 10, 10, 10)
    alpha = 1.0
    input1 = generate_random_input(shape, np.float32)
    input2 = generate_random_input(shape, np.float32)
    ms_perf = add_forward_perf(ms.Tensor(input1), ms.Tensor(input2), alpha)
    expect_perf = generate_expect_forward_perf(torch.Tensor(input1), torch.Tensor(input2), alpha)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
