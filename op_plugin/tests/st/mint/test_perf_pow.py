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
"""pow op performance test case"""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613

import time
import random
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE


def generate_positive_input(shape, dtype):
    """Generate test data."""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(0, 6, shape).astype(dtype)
    return np.random.uniform(0.1, 2.0, shape).astype(dtype)


def generate_exponent_input(shape, dtype):
    """Generate test data."""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(0, 5, shape).astype(dtype)
    return np.random.uniform(0.1, 3.0, shape).astype(dtype)


def pow_forward_perf(input_x, exponent):
    """Get MindSpore op forward performance."""
    op = mint.pow
    for _ in range(1000):
        _ = op(input_x, exponent)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = op(input_x, exponent)
    _pynative_executor.sync()
    end = time.time()
    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input_x, exponent):
    """Get PyTorch op forward performance."""
    op = torch.pow
    for _ in range(1000):
        _ = op(input_x, exponent)
    start = time.time()
    for _ in range(1000):
        _ = op(input_x, exponent)
    end = time.time()
    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_pow_tensor_tensor_perf(mode):
    """
    Feature: pow Tensor-Tensor forward performance.
    Description: compare pow performance between MindSpore and PyTorch.
    Expectation: MindSpore performance is within 1.1x of PyTorch performance.
    """
    shape = (10, 10, 10, 10, 10, 10)
    x_np = generate_positive_input(shape, np.float32)
    exp_np = generate_exponent_input(shape, np.float32)
    ms_perf = pow_forward_perf(ms.Tensor(x_np), ms.Tensor(exp_np))
    expect_perf = generate_expect_forward_perf(torch.Tensor(x_np), torch.Tensor(exp_np))
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="unessential")
@pytest.mark.parametrize("mode", ["pynative"])
def test_pow_tensor_scalar_perf(mode):
    """
    Feature: pow Tensor-Scalar forward performance.
    Description: compare pow performance between MindSpore and PyTorch.
    Expectation: MindSpore performance is within 1.1x of PyTorch performance.
    """
    shape = (10, 10, 10, 10, 10, 10)
    x_np = generate_positive_input(shape, np.float32)
    exponent = float(random.uniform(0.1, 3.0))
    ms_perf = pow_forward_perf(ms.Tensor(x_np), exponent)
    expect_perf = generate_expect_forward_perf(torch.Tensor(x_np), exponent)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
