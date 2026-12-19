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
""" ZeroPad3d op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
import torch
import torch.nn.functional as F
import numpy as np
import pytest

from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    """Generate random input data for testing"""
    return np.random.uniform(-10, 10, shape).astype(dtype)


def zeropad3d_forward_perf(input_tensor, pad):
    """get ms op forward performance"""
    def op(x):
        return mint.nn.functional.pad(x, pad, mode='constant', value=0)
    print("================shape: ", input_tensor.shape)

    for _ in range(1000):
        output = op(input_tensor)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(input_tensor)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input_tensor, pad):
    """get torch op forward performance"""
    def op(x):
        return F.pad(x, pad, mode='constant', value=0)
    print("================shape: ", input_tensor.shape)

    for _ in range(1000):
        output = op(input_tensor)

    start = time.time()
    for _ in range(1000):
        output = op(input_tensor)
    end = time.time()

    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_zeropad3d_perf(mode):
    """
    Feature: standard forward performance.
    Description: test ZeroPad3d op performance.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (10, 10, 10, 10, 10)
    pad = (1, 1, 1, 1, 1, 1)
    input_np = generate_random_input(shape, np.float32)
    ms_perf = zeropad3d_forward_perf(ms.Tensor(input_np), pad)
    expect_perf = generate_expect_forward_perf(torch.Tensor(input_np), pad)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
