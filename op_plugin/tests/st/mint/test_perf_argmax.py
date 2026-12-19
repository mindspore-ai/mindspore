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
"""argmax op performance test case"""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import numpy as np
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import pytest


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-1, 1, size=shape).astype(dtype)


def argmax_forward_perf(input_tensor, dim):
    """Get MindSpore argmax forward performance."""
    op = mint.argmax
    for _ in range(1000):
        _ = op(input_tensor, dim)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = op(input_tensor, dim)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def generate_expect_forward_perf(input_tensor, dim):
    """Get PyTorch argmax forward performance."""
    op = torch.argmax
    for _ in range(1000):
        _ = op(input_tensor, dim=dim)
    start = time.time()
    for _ in range(1000):
        _ = op(input_tensor, dim=dim)
    end = time.time()
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_argmax_perf(mode):
    """
    Feature: standard forward performance.
    Description: test argmax performance.
    Expectation: expect performance OK.
    """
    shape = (128, 256, 256)
    dim = -1
    input_np = generate_random_input(shape, np.float32)
    ms_perf = argmax_forward_perf(ms.Tensor(input_np), dim)
    expect_perf = generate_expect_forward_perf(torch.Tensor(input_np), dim)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
