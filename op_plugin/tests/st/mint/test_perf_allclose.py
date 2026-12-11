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
"""allclose op performance test case"""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613

import time
import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor

from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE


def generate_random_inputs(shape, dtype):
    """Generate random inputs for allclose performance test."""
    x = np.random.randn(*shape).astype(dtype)
    # Make y close to x to keep typical fast-path behavior comparable.
    y = x + np.random.uniform(-1e-7, 1e-7, shape).astype(dtype)
    return x, y


def allclose_forward_perf(x, y, rtol=1e-05, atol=1e-08, equal_nan=False):
    """Get MindSpore allclose forward performance (e2e)."""
    op = mint.allclose
    print("================shape: ", x.shape)

    for _ in range(1000):
        _ = op(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = op(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", end - start)
    return end - start


def generate_expect_forward_perf(x, y, rtol=1e-05, atol=1e-08, equal_nan=False):
    """Get PyTorch allclose forward performance (e2e) as reference."""
    op = torch.allclose
    print("================shape: ", tuple(x.shape))

    for _ in range(1000):
        _ = op(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan)

    start = time.time()
    for _ in range(1000):
        _ = op(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan)
    end = time.time()

    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_allclose_perf(mode):
    """
    Feature: allclose forward performance.
    Description: test allclose op performance between MindSpore and PyTorch.
    Expectation: MindSpore performance is within a reasonable range of PyTorch.
    """
    ms.set_device("CPU")
    shape = (10, 10, 10, 10, 10, 10)
    x_np, y_np = generate_random_inputs(shape, np.float32)

    ms_perf = allclose_forward_perf(ms.Tensor(x_np), ms.Tensor(y_np))
    expect_perf = generate_expect_forward_perf(torch.tensor(x_np), torch.tensor(y_np))

    # Performance verification: MindSpore time (after deducting background noise) does not exceed 1.1x of PyTorch
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
