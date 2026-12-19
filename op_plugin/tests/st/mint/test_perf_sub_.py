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
""" sub_ op performance test case """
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


def sub_tensor_forward_perf(input_data, other_data):
    """Get MindSpore sub_ tensor/tensor forward performance."""
    input_tensor = ms.Tensor(input_data)
    other_tensor = ms.Tensor(other_data)

    # Warm-up
    for _ in range(1000):
        _ = input_tensor.sub_(other_tensor, alpha=1)

    _pynative_executor.sync()
    start = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_tensor.sub_(other_tensor, alpha=1)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def generate_expect_sub_tensor_forward_perf(input_data, other_data):
    """Get PyTorch sub_ tensor/tensor forward performance."""
    op = torch.Tensor.sub_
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


def sub_scalar_forward_perf(input_data, other):
    """Get MindSpore sub_ tensor/scalar forward performance."""
    input_tensor = ms.Tensor(input_data)

    # Warm-up
    for _ in range(1000):
        _ = input_tensor.sub_(other, alpha=1)

    _pynative_executor.sync()
    start = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_tensor.sub_(other, alpha=1)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def generate_expect_sub_scalar_forward_perf(input_data, other):
    """Get PyTorch sub_ tensor/scalar forward performance."""
    op = torch.Tensor.sub_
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


def sub_tensor_alpha_forward_perf(input_data, other_data, alpha):
    """Get MindSpore sub_ tensor/tensor perf with alpha."""
    input_tensor = ms.Tensor(input_data)
    other_tensor = ms.Tensor(other_data)

    # Warm-up
    for _ in range(1000):
        _ = input_tensor.sub_(other_tensor, alpha=alpha)

    _pynative_executor.sync()
    start = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_tensor.sub_(other_tensor, alpha=alpha)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def generate_expect_sub_tensor_alpha_forward_perf(
        input_data, other_data, alpha):
    """Get PyTorch sub_ tensor/tensor perf with alpha."""
    op = torch.Tensor.sub_
    input_tensor = torch.Tensor(input_data)
    other_tensor = torch.Tensor(other_data)

    # Warm-up
    for _ in range(1000):
        _ = op(input_tensor, other_tensor, alpha=alpha)

    start = time.time()
    # Performance test
    for _ in range(1000):
        _ = op(input_tensor, other_tensor, alpha=alpha)
    end = time.time()

    return end - start


def sub_scalar_alpha_forward_perf(input_data, other, alpha):
    """Get MindSpore sub_ tensor/scalar perf with alpha."""
    input_tensor = ms.Tensor(input_data)

    # Warm-up
    for _ in range(1000):
        _ = input_tensor.sub_(other, alpha=alpha)

    _pynative_executor.sync()
    start = time.time()
    # Performance test
    for _ in range(1000):
        _ = input_tensor.sub_(other, alpha=alpha)
    _pynative_executor.sync()
    end = time.time()

    return end - start


def generate_expect_sub_scalar_alpha_forward_perf(
        input_data, other, alpha):
    """Get PyTorch sub_ tensor/scalar perf with alpha."""
    op = torch.Tensor.sub_
    input_tensor = torch.Tensor(input_data)

    # Warm-up
    for _ in range(1000):
        _ = op(input_tensor, other, alpha=alpha)

    start = time.time()
    # Performance test
    for _ in range(1000):
        _ = op(input_tensor, other, alpha=alpha)
    end = time.time()

    return end - start


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level1',
    card_mark='onecard', essential_mark='unessential'
)
@pytest.mark.parametrize('mode', ['pynative'])
def test_sub__perf(mode):
    """
    Feature: standard forward performance for sub_ tensor/tensor.
    Description: test sub_ op performance with tensor subtrahend.
    Expectation: expect performance OK.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input_data = generate_random_input(shape)
    other_data = generate_random_input(shape)
    ms_perf = sub_tensor_forward_perf(input_data, other_data)
    expect_perf = generate_expect_sub_tensor_forward_perf(
        input_data, other_data
    )
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 2.5).all()


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level1',
    card_mark='onecard', essential_mark='unessential'
)
@pytest.mark.parametrize('mode', ['pynative'])
def test_subs__perf(mode):
    """
    Feature: standard forward performance for sub_ tensor/scalar.
    Description: test sub_ op performance with scalar subtrahend.
    Expectation: expect performance OK.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input_data = generate_random_input(shape)
    other = generate_scalar_input()
    ms_perf = sub_scalar_forward_perf(input_data, other)
    expect_perf = generate_expect_sub_scalar_forward_perf(input_data, other)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 2.5).all()


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level1',
    card_mark='onecard', essential_mark='unessential'
)
@pytest.mark.parametrize('mode', ['pynative'])
def test_sub_alpha__perf(mode):
    """
    Feature: standard forward performance for sub_ tensor/tensor with alpha.
    Description: test sub_ op performance with tensor subtrahend and alpha.
    Expectation: expect performance OK.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input_data = generate_random_input(shape)
    other_data = generate_random_input(shape)
    alpha = 2.0
    ms_perf = sub_tensor_alpha_forward_perf(
        input_data, other_data, alpha
    )
    expect_perf = generate_expect_sub_tensor_alpha_forward_perf(
        input_data, other_data, alpha
    )
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 2.5).all()


@arg_mark(
    plat_marks=['cpu_linux'], level_mark='level1',
    card_mark='onecard', essential_mark='unessential'
)
@pytest.mark.parametrize('mode', ['pynative'])
def test_subs_alpha__perf(mode):
    """
    Feature: standard forward performance for sub_ tensor/scalar with alpha.
    Description: test sub_ op performance with scalar subtrahend and alpha.
    Expectation: expect performance OK.
    """
    shape = (10, 10, 10, 10, 10, 10)
    input_data = generate_random_input(shape)
    other = generate_scalar_input()
    alpha = 2.0
    ms_perf = sub_scalar_alpha_forward_perf(input_data, other, alpha)
    expect_perf = generate_expect_sub_scalar_alpha_forward_perf(
        input_data, other, alpha
    )
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 2.5).all()
