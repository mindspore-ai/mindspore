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
""" polar op performance test case """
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


def generate_random_abs(shape, dtype):
    """Generate random non-negative values for abs parameter."""
    return np.random.uniform(0.1, 2.0, shape).astype(dtype)


def generate_random_angle(shape, dtype):
    """Generate random angle values."""
    return np.random.uniform(-np.pi, np.pi, shape).astype(dtype)


def polar_forward_perf(abs_tensor, angle_tensor):
    """get ms op forward performance"""
    op = mint.polar
    print("================shape: ", abs_tensor.shape)
    for _ in range(1000):
        output = op(abs_tensor, angle_tensor)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(abs_tensor, angle_tensor)
    _pynative_executor.sync()
    end = time.time()
    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(abs_tensor, angle_tensor):
    """get torch op forward performance"""
    op = torch.polar
    print("================shape: ", abs_tensor.shape)
    for _ in range(1000):
        output = op(abs_tensor, angle_tensor)
    start = time.time()
    for _ in range(1000):
        output = op(abs_tensor, angle_tensor)
    end = time.time()
    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_polar_perf(mode):
    """
    Feature: polar forward performance.
    Description: test polar op performance between MindSpore and PyTorch.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (50, 10, 20)
    abs_data = generate_random_abs(shape, np.float32)
    angle_data = generate_random_angle(shape, np.float32)
    ms_perf = polar_forward_perf(ms.Tensor(abs_data), ms.Tensor(angle_data))
    expect_perf = generate_expect_forward_perf(torch.Tensor(abs_data), torch.Tensor(angle_data))
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
