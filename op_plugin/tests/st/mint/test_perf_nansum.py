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
""" nansum performance test case """
import time
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE
import torch


def generate_random_input(shape, dtype):
    """Generate random input data for nansum performance tests."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def nansum_forward_perf(input_tensor, dim=None):
    """Measure MindSpore nansum forward performance."""
    for _ in range(1000):
        _ = mint.nansum(input_tensor, dim=dim)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = mint.nansum(input_tensor, dim=dim)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def generate_expect_forward_perf(input_tensor, dim=None):
    """Measure PyTorch nansum forward performance."""
    for _ in range(1000):
        _ = torch.nansum(input_tensor, dim=dim)

    start = time.time()
    for _ in range(1000):
        _ = torch.nansum(input_tensor, dim=dim)
    end = time.time()
    return end - start


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='unessential'
)
@pytest.mark.parametrize('shape', [
    (1, 16, 128, 128),
    (1, 32, 64, 64),
    (1, 64, 32, 32),
])
def test_perf_nansum(shape):
    """
    Feature: performance test for nansum.
    Description: test performance of mint.nansum with different shapes.
    Expectation: performance meets threshold.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x_np = generate_random_input(shape, np.float32)
    ms_perf = nansum_forward_perf(ms.Tensor(x_np))
    torch_perf = generate_expect_forward_perf(torch.tensor(x_np))
    assert np.less(ms_perf - BACKGROUND_NOISE, torch_perf * 1.1).all()


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='unessential'
)
@pytest.mark.parametrize('shape', [
    (1, 16, 128, 128),
    (1, 32, 64, 64),
    (1, 64, 32, 32),
])
@pytest.mark.parametrize('dim', [0, 1, 2, 3, None])
def test_perf_nansum_dim(shape, dim):
    """
    Feature: performance test for nansum with dim.
    Description: test performance of mint.nansum with different dims.
    Expectation: performance meets threshold.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x_np = generate_random_input(shape, np.float32)
    ms_perf = nansum_forward_perf(ms.Tensor(x_np), dim=dim)
    torch_perf = generate_expect_forward_perf(torch.tensor(x_np), dim=dim)
    assert np.less(ms_perf - BACKGROUND_NOISE, torch_perf * 1.1).all()
