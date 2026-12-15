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
""" new_zeros op performance test case """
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


def generate_random_input(shape, dtype):
    """Generate random input tensor for new_zeros operation."""
    return np.random.randn(*shape).astype(dtype)


def new_zeros_forward_perf(input, size):
    """Get MindSpore new_zeros forward performance."""
    op = mint.Tensor.new_zeros
    print("================shape: ", size)
    # Warm-up runs
    for _ in range(1000):
        output = op(input, size)
    _pynative_executor.sync()
    start = time.time()
    # Timed runs
    for _ in range(1000):
        output = op(input, size)
    _pynative_executor.sync()
    end = time.time()
    print(f"MindSpore {op} e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input, size):
    """Get PyTorch new_zeros forward performance as reference."""
    op = torch.Tensor.new_zeros
    print("================shape: ", size)
    # Warm-up runs
    for _ in range(1000):
        output = op(input, size)
    start = time.time()
    # Timed runs
    for _ in range(1000):
        output = op(input, size)
    end = time.time()
    print(f"Torch {op} e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_new_zeros_perf(mode):
    """
    Feature: new_zeros forward performance.
    Description: test new_zeros op performance between MindSpore and PyTorch.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (10, 10, 10, 10, 10, 10)
    size = shape
    input = generate_random_input((1,), np.float32)
    ms_input = ms.Tensor(input)
    pt_input = torch.Tensor(input)

    ms_perf = new_zeros_forward_perf(ms_input, size)
    expect_perf = generate_expect_forward_perf(pt_input, size)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('size', [
    (100, 100),
    (50, 50, 50),
    (10, 10, 10, 10, 10),
])
def test_new_zeros_perf_sizes(mode, size):
    """
    Feature: new_zeros forward performance with various sizes.
    Description: test new_zeros op performance with different tensor sizes.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    input = generate_random_input((1,), np.float32)
    ms_input = ms.Tensor(input)
    pt_input = torch.Tensor(input)

    ms_perf = new_zeros_forward_perf(ms_input, size)
    expect_perf = generate_expect_forward_perf(pt_input, size)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('dtype', ['float16', 'float32', 'float64', 'int32', 'int64'])
def test_new_zeros_perf_dtypes(mode, dtype):
    """
    Feature: new_zeros forward performance with various dtypes.
    Description: test new_zeros op performance with different data types.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    size = (50, 50, 10)
    np_dtype = getattr(np, dtype)
    torch_dtype = getattr(torch, dtype)
    ms_dtype = getattr(ms, dtype)

    input = generate_random_input((1,), np_dtype)
    ms_input = ms.Tensor(input, dtype=ms_dtype)
    pt_input = torch.tensor(input, dtype=torch_dtype)

    ms_perf = new_zeros_forward_perf(ms_input, size)
    expect_perf = generate_expect_forward_perf(pt_input, size)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_new_zeros_perf_small_size(mode):
    """
    Feature: new_zeros forward performance with small size.
    Description: test new_zeros op performance with small tensor size.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    size = (2, 3)
    input = generate_random_input((1,), np.float32)
    ms_input = ms.Tensor(input)
    pt_input = torch.Tensor(input)

    ms_perf = new_zeros_forward_perf(ms_input, size)
    expect_perf = generate_expect_forward_perf(pt_input, size)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_new_zeros_perf_large_size(mode):
    """
    Feature: new_zeros forward performance with large size.
    Description: test new_zeros op performance with large tensor size.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    size = (100, 100, 100)
    input = generate_random_input((1,), np.float32)
    ms_input = ms.Tensor(input)
    pt_input = torch.Tensor(input)

    ms_perf = new_zeros_forward_perf(ms_input, size)
    expect_perf = generate_expect_forward_perf(pt_input, size)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
