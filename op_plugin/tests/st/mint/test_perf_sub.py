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
"""Sub op performance test case"""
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
    """Generate random test input data"""
    return np.random.randn(*shape).astype(dtype)


def sub_forward_perf(input1, input2):
    """Get MindSpore sub operator forward performance"""
    op = mint.sub

    # Warm-up run to exclude initialization time of first call
    for _ in range(1000):
        output = op(input1, input2)

    # Formal timing test
    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(input1, input2)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def generate_expect_forward_perf(input1, input2):
    """Get PyTorch sub operator forward performance (as benchmark)"""
    op = torch.sub

    # Warm-up run, consistent with MindSpore test
    for _ in range(1000):
        output = op(input1, input2)

    # Formal timing test
    start = time.time()
    for _ in range(1000):
        output = op(input1, input2)
    end = time.time()

    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_sub_perf(mode):
    """
    Feature: Standard forward performance.
    Description: Test sub op performance.
    Expectation: Expect performance to meet requirements.
    """
    # Test input shape (consistent with add test to ensure fair comparison)
    shape = (10, 10, 10, 10, 10, 10)
    # Generate two random inputs (subtraction requires two inputs of same shape, same logic as addition)
    input_data1 = generate_random_input(shape, np.float32)
    input_data2 = generate_random_input(shape, np.float32)

    # Test MindSpore and PyTorch sub performance respectively
    ms_perf = sub_forward_perf(ms.Tensor(input_data1), ms.Tensor(input_data2))
    expect_perf = generate_expect_forward_perf(torch.Tensor(input_data1), torch.Tensor(input_data2))

    # Performance verification: MindSpore time (after deducting background noise) does not exceed 1.1x of PyTorch
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
