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
""" less_equal op performance test case """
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


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.randn(*shape).astype(dtype)


def less_equal_forward_perf(x, other, loop):
    """Get MindSpore op forward performance."""
    op = mint.less_equal
    print("================shape: ", x.shape)
    for _ in range(loop):
        _ = op(x, other)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(loop):
        _ = op(x, other)
    _pynative_executor.sync()
    end = time.time()
    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(x, other, loop):
    """Get torch op forward performance."""
    op = torch.less_equal
    print("================shape: ", x.shape)
    for _ in range(loop):
        _ = op(x, other)
    start = time.time()
    for _ in range(loop):
        _ = op(x, other)
    end = time.time()
    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize(
    "shape, loop",
    [
        ((10, 10, 10, 10, 10, 10), 1000),
        ((1024, 1024), 200),
    ],
)
def test_less_equal_perf(mode, shape, loop):
    """
    Feature: less_equal forward performance.
    Description: test less_equal op performance between MindSpore and PyTorch.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    x_np = generate_random_input(shape, np.float32)
    other_np = generate_random_input(shape, np.float32)

    ms_perf = less_equal_forward_perf(ms.Tensor(x_np), ms.Tensor(other_np), loop)
    expect_perf = generate_expect_forward_perf(torch.tensor(x_np), torch.tensor(other_np), loop)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
