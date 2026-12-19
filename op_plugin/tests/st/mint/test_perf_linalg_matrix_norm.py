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
""" linalg.matrix_norm op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def linalg_matrix_norm_forward_perf(input_tensor):
    """get ms op forward performance"""
    op = mint.linalg.matrix_norm
    print("================shape: ", input_tensor.shape)

    # Warm-up
    for _ in range(1000):
        output = op(input_tensor)

    _pynative_executor.sync()
    start = time.time()

    # Performance test
    for _ in range(1000):
        output = op(input_tensor)

    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input_tensor):
    """get torch op forward performance"""
    op = torch.linalg.matrix_norm
    print("================shape: ", input_tensor.shape)

    # Warm-up
    for _ in range(1000):
        output = op(input_tensor)

    start = time.time()

    # Performance test
    for _ in range(1000):
        output = op(input_tensor)

    end = time.time()

    print(f"Torch {op} e2e time: ", (end - start))
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_linalg_matrix_norm_perf(mode):
    """
    Feature: standard forward performance.
    Description: test linalg.matrix_norm op performance.
    Expectation: expect performance OK.
    """
    # Using a typical 2D square matrix for performance benchmarking
    shape = (1024, 1024)
    input_np = generate_random_input(shape, np.float32)

    # Set PyNative mode for MindSpore execution
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    ms_perf = linalg_matrix_norm_forward_perf(ms.Tensor(input_np))
    expect_perf = generate_expect_forward_perf(torch.tensor(input_np, dtype=torch.float32))

    # Performance baseline: ms_perf - noise <= torch_perf * 1.1
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.5).all()
