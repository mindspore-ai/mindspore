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
""" isfinite op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark

def generate_isfinite_input(shape, dtype):
    """Generate input parameters suitable for isfinite operation"""
    return np.random.randn(*shape).astype(dtype)

def isfinite_forward_perf(x):
    """Get forward performance of MindSpore isfinite operation"""
    op = mint.isfinite
    print(f"================shape: {x.shape}")

    # Warm-up run
    for _ in range(1000):
        output = op(x)
    _pynative_executor.sync()

    start = time.time()
    # Formal timing run
    for _ in range(1000):
        output = op(x)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start

def generate_expect_forward_perf(x):
    """Get forward performance of PyTorch isfinite operation as reference"""
    op = torch.isfinite
    print(f"================shape: {x.shape}")

    # Warm-up run
    for _ in range(1000):
        output = op(x)
    start = time.time()
    # Formal timing run
    for _ in range(1000):
        output = op(x)
    end = time.time()

    print(f"Torch {op} e2e time: ", end - start)
    return end - start

@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_isfinite_perf(mode):
    """
    Feature: isfinite forward performance.
    Description: test isfinite op performance between MindSpore and PyTorch.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (1024, 1024)  # Test matrix dimension
    dtype = np.float32

    x = generate_isfinite_input(shape, dtype)
    ms_perf = isfinite_forward_perf(ms.Tensor(x))
    expect_perf = generate_expect_forward_perf(torch.tensor(x))

    # Check that MindSpore performance is within 110% of PyTorch performance
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
