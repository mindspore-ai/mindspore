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
""" div_ op performance test case """
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import random
import mindspore as ms
from mindspore.common.api import _pynative_executor
import numpy as np
import pytest
import torch
from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE


def generate_random_input(shape):
    """Generate random float32 input data."""
    return np.random.uniform(-1, 1, shape).astype(np.float32)


def generate_scalar_input():
    """Generate random scalar input."""
    return random.random()


def div_tensor_forward_perf(input_data, other_data):
    """Get MindSpore div_ tensor/tensor forward performance."""
    input_tensor = ms.Tensor(input_data)
    other_tensor = ms.Tensor(other_data)

    # Warm-up
    for _ in range(1000):
        _ = input_tensor.div_(other_tensor)

    _pynative_executor.sync()
    start = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_tensor.div_(other_tensor)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def generate_expect_div_tensor_forward_perf(input_data, other_data):
    """Get PyTorch div_ tensor/tensor forward performance."""
    op = torch.Tensor.div_
    input_tensor = torch.Tensor(input_data)
    other_tensor = torch.Tensor(other_data)

    # Warm-up
    for _ in range(1000):
        _ = op(input_tensor, other_tensor)

    start = time.time()
    # Performance test
    for _ in range(1000):
        _ = op(input_tensor, other_tensor)
    end = time.time()

    return end - start


def div_scalar_forward_perf(input_data, other):
    """Get MindSpore div_ tensor/scalar forward performance."""
    input_tensor = ms.Tensor(input_data)

    # Warm-up
    for _ in range(1000):
        _ = input_tensor.div_(other)

    _pynative_executor.sync()
    start = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_tensor.div_(other)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def generate_expect_div_scalar_forward_perf(input_data, other):
    """Get PyTorch div_ tensor/scalar forward performance."""
    op = torch.Tensor.div_
    input_tensor = torch.Tensor(input_data)

    # Warm-up
    for _ in range(1000):
        _ = op(input_tensor, other)

    start = time.time()
    # Performance test
    for _ in range(1000):
        _ = op(input_tensor, other)
    end = time.time()

    return end - start


def divmod_tensor_forward_perf(input_data, other_data, rounding_mode):
    """Get MindSpore div_ tensor/tensor perf with rounding_mode."""
    input_tensor = ms.Tensor(input_data)
    other_tensor = ms.Tensor(other_data)

    # Warm-up
    for _ in range(1000):
        _ = input_tensor.div_(other_tensor, rounding_mode=rounding_mode)

    _pynative_executor.sync()
    start = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_tensor.div_(other_tensor, rounding_mode=rounding_mode)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def generate_expect_divmod_tensor_forward_perf(
        input_data, other_data, rounding_mode):
    """Get PyTorch div_ tensor/tensor perf with rounding_mode."""
    op = torch.Tensor.div_
    input_tensor = torch.Tensor(input_data)
    other_tensor = torch.Tensor(other_data)

    # Warm-up
    for _ in range(1000):
        _ = op(input_tensor, other_tensor, rounding_mode=rounding_mode)

    start = time.time()
    # Performance test
    for _ in range(1000):
        _ = op(input_tensor, other_tensor, rounding_mode=rounding_mode)
    end = time.time()

    return end - start


def divmod_scalar_forward_perf(input_data, other, rounding_mode):
    """Get MindSpore div_ tensor/scalar perf with rounding_mode."""
    input_tensor = ms.Tensor(input_data)

    # Warm-up
    for _ in range(1000):
        _ = input_tensor.div_(other, rounding_mode=rounding_mode)

    _pynative_executor.sync()
    start = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_tensor.div_(other, rounding_mode=rounding_mode)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def generate_expect_divmod_scalar_forward_perf(
        input_data, other, rounding_mode):
    """Get PyTorch div_ tensor/scalar perf with rounding_mode."""
    op = torch.Tensor.div_
    input_tensor = torch.Tensor(input_data)

    # Warm-up
    for _ in range(1000):
        _ = op(input_tensor, other, rounding_mode=rounding_mode)

    start = time.time()
    # Performance test
    for _ in range(1000):
        _ = op(input_tensor, other, rounding_mode=rounding_mode)
    end = time.time()

    return end - start


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level1',
    card_mark='onecard', essential_mark='unessential'
)
@pytest.mark.parametrize('mode', ['pynative'])
def test_div__perf(mode):
    """
    Feature: standard forward performance for div_ tensor/tensor.
    Description: test div_ op performance with tensor divisor.
    Expectation: expect performance OK.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input_data = generate_random_input(shape)
    other_data = generate_random_input(shape)
    ms_perf = div_tensor_forward_perf(input_data, other_data)
    expect_perf = generate_expect_div_tensor_forward_perf(
        input_data, other_data
    )
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 2.5).all()


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level1',
    card_mark='onecard', essential_mark='unessential'
)
@pytest.mark.parametrize('mode', ['pynative'])
def test_divs__perf(mode):
    """
    Feature: standard forward performance for div_ tensor/scalar.
    Description: test div_ op performance with scalar divisor.
    Expectation: expect performance OK.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input_data = generate_random_input(shape)
    other = generate_scalar_input()
    ms_perf = div_scalar_forward_perf(input_data, other)
    expect_perf = generate_expect_div_scalar_forward_perf(input_data, other)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 2.5).all()


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level1',
    card_mark='onecard', essential_mark='unessential'
)
@pytest.mark.parametrize('mode', ['pynative'])
def test_divmod__perf(mode):
    """
    Feature: standard forward performance for div_ tensor/tensor with floor.
    Description: test div_ op performance with tensor divisor and
    rounding_mode="floor".
    Expectation: expect performance OK.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input_data = generate_random_input(shape)
    other_data = generate_random_input(shape)
    ms_perf = divmod_tensor_forward_perf(
        input_data, other_data, rounding_mode="floor"
    )
    expect_perf = generate_expect_divmod_tensor_forward_perf(
        input_data, other_data, rounding_mode="floor"
    )
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 2.5).all()


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level1',
    card_mark='onecard', essential_mark='unessential'
)
@pytest.mark.parametrize('mode', ['pynative'])
def test_divmods__perf(mode):
    """
    Feature: standard forward performance for div_ tensor/scalar with floor.
    Description: test div_ op performance with scalar divisor and
    rounding_mode="floor".
    Expectation: expect performance OK.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input_data = generate_random_input(shape)
    other = generate_scalar_input()
    ms_perf = divmod_scalar_forward_perf(
        input_data, other, rounding_mode="floor"
    )
    expect_perf = generate_expect_divmod_scalar_forward_perf(
        input_data, other, rounding_mode="floor"
    )
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 2.5).all()
