# Copyright 2024 Huawei Technologies Co., Ltd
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
""" eye op performance test case """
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


def generate_eye_input(shape, dtype):
    """Generate input parameters suitable for eye operation (n, m, k, etc.)"""
    n, m = shape
    k = 0  # Main diagonal
    return n, m, k, dtype


def eye_forward_perf(n, m, k, dtype):
    """Get forward performance of MindSpore eye operation"""
    op = mint.eye
    print(f"================shape: ({n}, {m}), k: {k}")
    ms_dtype = ms.float32 if dtype == np.float32 else ms.float64
    # Warm-up run
    for _ in range(1000):
        output = op(n, m, dtype=ms_dtype)
    _pynative_executor.sync()
    start = time.time()
    # Formal timing run
    for _ in range(1000):
        output = op(n, m, dtype=ms_dtype)
    _pynative_executor.sync()
    end = time.time()
    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(n, m, k, dtype):
    """Get forward performance of PyTorch eye operation as reference"""
    op = torch.eye
    print(f"================shape: ({n}, {m}), k: {k}")
    # Convert data type to corresponding PyTorch type
    torch_dtype = torch.float32 if dtype == np.float32 else torch.float64
    for _ in range(1000):
        output = op(n, m, dtype=torch_dtype)
    start = time.time()
    # Formal timing run
    for _ in range(1000):
        output = op(n, m, dtype=torch_dtype)
    end = time.time()
    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_eye_perf(mode):
    """
    Feature: eye forward performance.
    Description: test eye op performance between MindSpore and PyTorch.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (1024, 1024)  # Test matrix dimension
    dtype = np.float32
    n, m, k, dtype = generate_eye_input(shape, dtype)
    ms_perf = eye_forward_perf(n, m, k, dtype)
    expect_perf = generate_expect_forward_perf(n, m, k, dtype)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
