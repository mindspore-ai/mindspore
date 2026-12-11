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
""" index_put_ performance test case """
import time
import mindspore as ms
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch
import numpy as np
import pytest


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-10, 10, shape).astype(dtype)


def index_put_forward_perf(input_tensor, indices, values, accumulate):
    """Get ms op forward performance."""
    for _ in range(1000):
        output = input_tensor.index_put_(
            indices, values, accumulate=accumulate)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = input_tensor.index_put_(
            indices, values, accumulate=accumulate)
    _pynative_executor.sync()
    end = time.time()
    return end - start


def generate_expect_forward_perf(input_tensor, indices, values, accumulate):
    """Get torch op forward performance."""
    for _ in range(1000):
        output = input_tensor.index_put_(
            indices, values, accumulate=accumulate)

    start = time.time()
    for _ in range(1000):
        output = input_tensor.index_put_(
            indices, values, accumulate=accumulate)
    end = time.time()
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_perf_index_put__single_index(mode):
    """
    Feature: performance test for single index.
    Description: test index_put_ performance with single index tensor.
    Expectation: performance meets requirements.
    """
    shape = (100, 200, 50)
    x = generate_random_input(shape, np.float32)
    values = generate_random_input((10, 200, 50), np.float32)
    indices = (np.arange(0, 10, dtype=np.int32),)
    accumulate = False
    ms_perf = index_put_forward_perf(
        ms.Tensor(x), (ms.Tensor(indices[0], dtype=ms.int32),),
        ms.Tensor(values), accumulate)
    expect_perf = generate_expect_forward_perf(
        torch.tensor(x), (torch.tensor(indices[0], dtype=torch.int32),),
        torch.tensor(values), accumulate)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_perf_index_put__multi_index(mode):
    """
    Feature: performance test for multiple indices.
    Description: test index_put_ performance with multiple index tensors.
    Expectation: performance meets requirements.
    """
    shape = (100, 200, 50)
    x = generate_random_input(shape, np.float32)
    values = generate_random_input((10, 50), np.float32)
    # Use same-length indices that can be broadcast together
    indices = (np.arange(0, 10, dtype=np.int32),
               np.arange(0, 10, dtype=np.int32))
    accumulate = False
    ms_indices = (ms.Tensor(indices[0], dtype=ms.int32),
                  ms.Tensor(indices[1], dtype=ms.int32))
    torch_indices = (torch.tensor(indices[0], dtype=torch.int32),
                     torch.tensor(indices[1], dtype=torch.int32))
    ms_perf = index_put_forward_perf(
        ms.Tensor(x), ms_indices, ms.Tensor(values), accumulate)
    expect_perf = generate_expect_forward_perf(
        torch.tensor(x), torch_indices, torch.tensor(values), accumulate)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_perf_index_put__accumulate(mode):
    """
    Feature: performance test for accumulate mode.
    Description: test index_put_ performance with accumulate=True.
    Expectation: performance meets requirements.
    """
    shape = (100, 200, 50)
    x = generate_random_input(shape, np.float32)
    values = generate_random_input((10, 200, 50), np.float32)
    indices = (np.arange(0, 10, dtype=np.int32),)
    accumulate = True
    ms_perf = index_put_forward_perf(
        ms.Tensor(x), (ms.Tensor(indices[0], dtype=ms.int32),),
        ms.Tensor(values), accumulate)
    expect_perf = generate_expect_forward_perf(
        torch.tensor(x), (torch.tensor(indices[0], dtype=torch.int32),),
        torch.tensor(values), accumulate)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_perf_index_put__large_tensor(mode):
    """
    Feature: performance test for large tensor.
    Description: test index_put_ performance with large input tensor.
    Expectation: performance meets requirements.
    """
    shape = (200, 200, 50)
    x = generate_random_input(shape, np.float32)
    values = generate_random_input((20, 200, 50), np.float32)
    indices = (np.arange(0, 20, dtype=np.int32),)
    accumulate = False
    ms_perf = index_put_forward_perf(
        ms.Tensor(x), (ms.Tensor(indices[0], dtype=ms.int32),),
        ms.Tensor(values), accumulate)
    expect_perf = generate_expect_forward_perf(
        torch.tensor(x), (torch.tensor(indices[0], dtype=torch.int32),),
        torch.tensor(values), accumulate)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_perf_index_put__broadcast(mode):
    """
    Feature: performance test for broadcast scenario.
    Description: test index_put_ performance with broadcast values.
    Expectation: performance meets requirements.
    """
    shape = (100, 200, 50)
    x = generate_random_input(shape, np.float32)
    values = generate_random_input((50,), np.float32)
    indices = (np.arange(0, 10, dtype=np.int32),)
    accumulate = False
    ms_perf = index_put_forward_perf(
        ms.Tensor(x), (ms.Tensor(indices[0], dtype=ms.int32),),
        ms.Tensor(values), accumulate)
    expect_perf = generate_expect_forward_perf(
        torch.tensor(x), (torch.tensor(indices[0], dtype=torch.int32),),
        torch.tensor(values), accumulate)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
