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
""" nonzero op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch

def generate_random_input(shape, dtype):
    """Generate test data."""
    if dtype == np.bool_:
        return np.random.choice([True, False], size=shape)
    data = np.random.choice([0, 1], size=shape, p=[0.5, 0.5]).astype(dtype)
    return data

def nonzero_forward_perf(input_tensor):
    """get ms op forward performance"""
    op = mint.nonzero
    print(f"================shape: {input_tensor.shape}")

    # Warmup
    for _ in range(1000):
        output = op(input_tensor)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(input_tensor)
    _pynative_executor.sync()
    end = time.time()

    duration = (end - start) / 1000
    print(f"MindSpore {op} average time: {duration * 1000:.4f} ms")
    return duration

def generate_expect_forward_perf(input_tensor):
    """get torch op forward performance"""
    op = torch.nonzero

    # Warmup
    for _ in range(1000):
        output = op(input_tensor)

    start = time.time()
    for _ in range(1000):
        output = op(input_tensor)
    end = time.time()

    duration = (end - start) / 1000
    print(f"Torch {op} average time: {duration * 1000:.4f} ms")
    return duration

@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('dtype', [np.float32])
@pytest.mark.parametrize('shape', [(1000, 1000)])
def test_nonzero_perf(mode, dtype, shape):
    """
    Feature: standard forward performance.
    Description: test nonzero op performance.
    Expectation: expect performance OK (MS <= PT * 1.1)
    """
    x = generate_random_input(shape, dtype)
    ms_input = ms.tensor(x)
    pt_input = torch.tensor(x)

    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    ms_perf = nonzero_forward_perf(ms_input)
    pt_perf = generate_expect_forward_perf(pt_input)

    performance_check = ms_perf - BACKGROUND_NOISE <= pt_perf * 1.1

    print(f"Performance Check: {performance_check} (Diff: {ms_perf - pt_perf:.6f}s)")
    assert np.less(ms_perf - BACKGROUND_NOISE, pt_perf * 1.1).all()
