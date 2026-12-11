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
""" adaptive_avg_pool3d op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import torch.nn.functional as F_pt
import numpy as np
import pytest


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.randn(*shape).astype(dtype)


def adaptive_avg_pool3d_forward_perf(input_ms, output_size):
    """get ms op forward performance"""
    print("================shape: ", input_ms.shape)

    for _ in range(1000):
        output = mint.nn.functional.adaptive_avg_pool3d(input_ms, output_size)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = mint.nn.functional.adaptive_avg_pool3d(input_ms, output_size)
    _pynative_executor.sync()
    end = time.time()

    print("MindSpore adaptive_avg_pool3d e2e time: ", (end-start))
    return end-start


def generate_expect_forward_perf(input_pt, output_size):
    """get torch op forward performance"""
    print("================shape: ", input_pt.shape)

    for _ in range(1000):
        output = F_pt.adaptive_avg_pool3d(input_pt, output_size)

    start = time.time()
    for _ in range(1000):
        output = F_pt.adaptive_avg_pool3d(input_pt, output_size)
    end = time.time()

    print("Torch adaptive_avg_pool3d e2e time: ", end-start)
    return end-start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_adaptive_avg_pool3d_perf(mode):
    """
    Feature: standard forward performance.
    Description: test adaptive_avg_pool3d op performance.
    Expectation: expect performance OK.
    """
    shape = (4, 3, 16, 16, 16)
    output_size = (8, 8, 8)

    input_np = generate_random_input(shape, np.float32)
    ms_perf = adaptive_avg_pool3d_forward_perf(ms.Tensor(input_np), output_size)
    expect_perf = generate_expect_forward_perf(torch.Tensor(input_np), output_size)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
