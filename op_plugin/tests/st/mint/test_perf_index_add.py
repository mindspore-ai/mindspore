# Copyright 2025 Huawei Technologies Co., Ltd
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
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
""" index_add performance test case """
import time
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import numpy as np
import pytest


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-10, 10, shape).astype(dtype)


def index_add_forward_perf(input_tensor, dim, index, source, alpha):
    """Get ms op forward performance."""
    for _ in range(1000):
        _ = mint.index_add(input_tensor, dim, index, source, alpha=alpha)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = mint.index_add(input_tensor, dim, index, source, alpha=alpha)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def generate_expect_forward_perf(input_tensor, dim, index, source, alpha):
    """Get torch op forward performance."""
    for _ in range(1000):
        _ = torch.index_add(input_tensor, dim, index, source, alpha=alpha)

    start = time.time()
    for _ in range(1000):
        _ = torch.index_add(input_tensor, dim, index, source, alpha=alpha)
    end = time.time()
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_perf_index_add_basic(mode):
    """
    Feature: performance test for basic scenario.
    Description: test index_add performance with dim=0 index tensor.
    Expectation: performance meets requirements.
    """
    shape = (100, 200, 50)
    x = generate_random_input(shape, np.float32)
    source = generate_random_input((10, 200, 50), np.float32)
    dim = 0
    index = np.arange(0, 10, dtype=np.int32)
    alpha = 1.0
    ms_perf = index_add_forward_perf(
        ms.Tensor(x), dim, ms.Tensor(index, dtype=ms.int32),
        ms.Tensor(source), alpha)
    expect_perf = generate_expect_forward_perf(
        torch.tensor(x), dim, torch.tensor(index, dtype=torch.int32),
        torch.tensor(source), alpha)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_perf_index_add_dim1(mode):
    """
    Feature: performance test for dim=1 scenario.
    Description: test index_add performance with dim=1 index tensor.
    Expectation: performance meets requirements.
    """
    shape = (50, 100, 200)
    x = generate_random_input(shape, np.float32)
    source = generate_random_input((50, 10, 200), np.float32)
    dim = 1
    index = np.arange(0, 10, dtype=np.int32)
    alpha = 1.0
    ms_perf = index_add_forward_perf(
        ms.Tensor(x), dim, ms.Tensor(index, dtype=ms.int32),
        ms.Tensor(source), alpha)
    expect_perf = generate_expect_forward_perf(
        torch.tensor(x), dim, torch.tensor(index, dtype=torch.int32),
        torch.tensor(source), alpha)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_perf_index_add_alpha(mode):
    """
    Feature: performance test for alpha parameter.
    Description: test index_add performance with alpha scaling.
    Expectation: performance meets requirements.
    """
    shape = (100, 200, 50)
    x = generate_random_input(shape, np.float32)
    source = generate_random_input((10, 200, 50), np.float32)
    dim = 0
    index = np.arange(0, 10, dtype=np.int32)
    alpha = 2.0
    ms_perf = index_add_forward_perf(
        ms.Tensor(x), dim, ms.Tensor(index, dtype=ms.int32),
        ms.Tensor(source), alpha)
    expect_perf = generate_expect_forward_perf(
        torch.tensor(x), dim, torch.tensor(index, dtype=torch.int32),
        torch.tensor(source), alpha)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
