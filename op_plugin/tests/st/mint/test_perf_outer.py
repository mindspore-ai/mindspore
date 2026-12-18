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
"""outer op performance test case"""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
import torch
import numpy as np
import pytest

from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    """Generate random input data for testing"""
    return np.random.uniform(-10, 10, shape).astype(dtype)


def outer_forward_perf(vec1, vec2):
    """get ms op forward performance"""
    op = mint.outer
    print("================shape: ", vec1.shape, vec2.shape)

    for _ in range(1000):
        output = op(vec1, vec2)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(vec1, vec2)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(vec1, vec2):
    """get torch op forward performance"""
    op = torch.outer
    print("================shape: ", vec1.shape, vec2.shape)

    for _ in range(1000):
        output = op(vec1, vec2)

    start = time.time()
    for _ in range(1000):
        output = op(vec1, vec2)
    end = time.time()

    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_outer_perf(mode):
    """
    Feature: standard forward performance for outer.
    Description: test outer op performance.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    # Large vectors for performance testing
    vec1_shape = (1000,)
    vec2_shape = (500,)

    vec1_data = generate_random_input(vec1_shape, np.float32)
    vec2_data = generate_random_input(vec2_shape, np.float32)

    ms_perf = outer_forward_perf(
        ms.Tensor(vec1_data), ms.Tensor(vec2_data))
    expect_perf = generate_expect_forward_perf(
        torch.Tensor(vec1_data), torch.Tensor(vec2_data))

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
