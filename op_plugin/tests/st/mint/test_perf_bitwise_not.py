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
""" bitwise_not op performance test case """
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
    """Generate test data for bitwise_not."""
    if np.issubdtype(dtype, np.integer):
        if np.issubdtype(dtype, np.signedinteger):
            iinfo = np.iinfo(dtype)
            return np.random.randint(iinfo.min, iinfo.max + 1, shape, dtype=dtype)
        iinfo = np.iinfo(dtype)
        return np.random.randint(0, iinfo.max + 1, shape, dtype=dtype)
    if dtype == np.bool_:
        return np.random.choice([False, True], shape, [0.5, 0.5])
    return np.random.randn(*shape).astype(dtype)


def bitwise_not_forward_perf(input):
    """get ms op forward performance"""
    op = mint.bitwise_not
    print("================shape: ", input.shape)

    for _ in range(1000):
        output = op(input)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(input)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end-start))
    return end-start


def generate_expect_forward_perf(input):
    """get torch op forward performance"""
    op = torch.bitwise_not
    print("================shape: ", input.shape)

    for _ in range(1000):
        output = op(input)

    start = time.time()
    for _ in range(1000):
        output = op(input)
    end = time.time()

    print(f"Torch {op} e2e time: ", end-start)
    return end-start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_bitwise_not_perf(mode):
    """
    Feature: bitwise_not operator performance test.
    Description: test bitwise_not op forward performance with large tensor.
    Expectation: performance within acceptable range compared to PyTorch.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input = generate_random_input(shape, np.int32)
    ms_perf = bitwise_not_forward_perf(ms.Tensor(input))
    expect_perf = generate_expect_forward_perf(torch.tensor(input))
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
