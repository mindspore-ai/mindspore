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
""" dot op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import torch
import numpy as np
import pytest
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark


def generate_random_inputs_for_dot(shape, dtype):
    """Generate random 1D inputs suitable for dot operation"""
    input1 = np.abs(np.random.randn(*shape)).astype(dtype)
    input2 = np.abs(np.random.randn(*shape)).astype(dtype)
    return input1, input2


def dot_forward_perf(input1, input2):
    """Get forward performance of MindSpore mint.dot operation"""
    op = mint.dot
    print("================input1 shape:", input1.shape, "input2 shape:", input2.shape)
    # Warm-up runs
    for _ in range(1000):
        _ = op(input1, input2)

    _pynative_executor.sync()
    start = time.time()
    # Formal timing runs
    for _ in range(1000):
        _ = op(input1, input2)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time:", end - start)
    return end - start


def generate_expect_forward_perf_for_dot(input1, input2):
    """Get forward performance of PyTorch torch.dot operation as reference"""
    op = torch.dot
    print("================input1 shape:", input1.shape, "input2 shape:", input2.shape)
    # Warm-up runs
    for _ in range(1000):
        _ = op(input1, input2)

    start = time.time()
    # Formal timing runs
    for _ in range(1000):
        _ = op(input1, input2)
    end = time.time()

    print(f"Torch {op} e2e time:", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level2', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_dot_perf(mode):
    """
    Feature: dot forward performance.
    Description: test dot op performance between MindSpore mint.dot and PyTorch torch.dot.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    # 1D inputs only (dot semantics)
    shape = (4096,)
    input1_np, input2_np = generate_random_inputs_for_dot(shape, np.float32)
    # MindSpore performance
    ms_input1 = ms.Tensor(input1_np)
    ms_input2 = ms.Tensor(input2_np)
    ms_perf = dot_forward_perf(ms_input1, ms_input2)
    # PyTorch performance reference
    torch_input1 = torch.tensor(input1_np)
    torch_input2 = torch.tensor(input2_np)
    expect_perf = generate_expect_forward_perf_for_dot(torch_input1, torch_input2)
    # Performance check
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
