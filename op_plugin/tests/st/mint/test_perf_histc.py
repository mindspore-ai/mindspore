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
""" histc op performance test case """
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


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.randn(*shape).astype(dtype)


def histc_forward_perf(input_tensor, bins, min_val, max_val):
    """get ms op forward performance"""
    op = mint.histc
    print("================shape: ", input_tensor.shape)

    for _ in range(1000):
        output = op(input_tensor, bins=bins, min=min_val, max=max_val)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(input_tensor, bins=bins, min=min_val, max=max_val)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input_tensor, bins, min_val, max_val):
    """get torch op forward performance"""
    op = torch.histc
    print("================shape: ", input_tensor.shape)

    for _ in range(1000):
        output = op(input_tensor, bins=bins, min=min_val, max=max_val)

    start = time.time()
    for _ in range(1000):
        output = op(input_tensor, bins=bins, min=min_val, max=max_val)
    end = time.time()

    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_histc_perf(mode):
    """
    Feature: standard forward performance.
    Description: test histc op performance.
    Expectation: expect performance OK.
    """
    shape = (10, 10, 10, 10, 10, 10)
    bins = 100
    min_val = -10.0
    max_val = 10.0
    input_data = generate_random_input(shape, np.float32)
    ms_perf = histc_forward_perf(ms.Tensor(input_data), bins, min_val, max_val)
    expect_perf = generate_expect_forward_perf(torch.Tensor(input_data), bins, min_val, max_val)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
