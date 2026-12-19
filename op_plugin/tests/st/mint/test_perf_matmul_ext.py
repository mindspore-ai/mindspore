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
"""Performance test cases for mint.matmul operator extension comparing with PyTorch implementation."""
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


def matmul_forward_perf(input_x, input_y):
    """Measure MindSpore mint.matmul forward performance (end-to-end)."""
    op = mint.matmul

    # Warmup
    for _ in range(100):
        output = op(input_x, input_y)

    _pynative_executor.sync()
    start_time = time.time()
    for _ in range(1000):
        output = op(input_x, input_y)
    _pynative_executor.sync()
    end_time = time.time()

    duration = end_time - start_time
    print(f"MindSpore {op} e2e time: ", duration)
    return duration


def generate_expect_forward_perf(input_x, input_y):
    """Measure PyTorch torch.matmul forward performance (end-to-end)."""
    op = torch.matmul

    # Warmup
    for _ in range(100):
        output = op(input_x, input_y)

    start_time = time.time()
    for _ in range(1000):
        output = op(input_x, input_y)
    end_time = time.time()

    duration = end_time - start_time
    print(f"Torch {op} e2e time: ", duration)
    return duration


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='unessential',
)
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('dtype', [np.float32])
def test_matmul_ext_perf(mode, dtype):
    """
    Feature: Performance comparison test for matmul_ext (mint.matmul).
    Description:
      - Execute MindSpore `mint.matmul` in PyNative mode repeatedly and
        measure end-to-end time.
      - Use PyTorch `torch.matmul` as the reference with the same
        procedure.
      - Verify MindSpore time (minus background noise) is within 110% of
        the reference time.
    Expectation: expect performance OK.
    """
    if mode == 'pynative':
        ms.set_context(mode=ms.PYNATIVE_MODE)

    # Configure shapes (m, k) * (k, n)
    # Using a moderate size matrix to ensure calculation dominates overhead
    m, k, n = 128, 128, 128

    # Generate random data
    x_np = np.random.randn(m, k).astype(dtype)
    y_np = np.random.randn(k, n).astype(dtype)

    # Prepare MindSpore inputs
    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)

    # Prepare PyTorch inputs
    pt_x = torch.from_numpy(x_np)
    pt_y = torch.from_numpy(y_np)

    # Measure Performance
    ms_perf = matmul_forward_perf(ms_x, ms_y)
    expect_perf = generate_expect_forward_perf(pt_x, pt_y)

    # Performance Check: (MS_Time - Noise) < Torch_Time * 1.1
    # Note: BACKGROUND_NOISE handles framework overhead deduction
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
