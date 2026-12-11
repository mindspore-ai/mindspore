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
# software distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""narrow_op op performance test case"""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import numpy as np
import mindspore as ms
from mindspore.common.api import _pynative_executor
from mindspore.ops.auto_generate import narrow_op
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import pytest


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def narrow_forward_perf(x, dim, start, length):
    """Get MindSpore narrow forward performance."""
    for _ in range(1000):
        _ = narrow_op(x, dim, start, length)

    _pynative_executor.sync()
    start_time = time.time()
    for _ in range(1000):
        _ = narrow_op(x, dim, start, length)
    _pynative_executor.sync()
    end_time = time.time()

    return end_time - start_time


def generate_expect_narrow_forward_perf(x, dim, start, length):
    """Get PyTorch narrow forward performance."""
    for _ in range(1000):
        _ = torch.narrow(x, dim=dim, start=start, length=length)

    start_time = time.time()
    for _ in range(1000):
        _ = torch.narrow(x, dim=dim, start=start, length=length)
    end_time = time.time()

    return end_time - start_time


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_narrow_perf(mode):
    """
    Feature: Standard forward performance for narrow
    Description: Test narrow op performance
    Expectation: Expect performance OK
    """
    del mode
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    np.random.seed(0)
    x = generate_random_input((128, 1024), np.float32)
    dim, start, length = 1, 128, 768

    ms_perf = narrow_forward_perf(ms.Tensor(x), dim, start, length)
    expect_perf = generate_expect_narrow_forward_perf(
        torch.Tensor(x), dim, start, length
    )

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
