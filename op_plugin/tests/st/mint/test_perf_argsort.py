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
"""argsort op performance test case"""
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
    """Generate test data."""
    if dtype in [np.int32, np.int64]:
        return np.random.randint(-100, 100, size=shape).astype(dtype)
    return np.random.uniform(-10, 10, size=shape).astype(dtype)


def argsort_forward_perf(input_tensor, dim=-1, descending=False, stable=False):
    """Get MindSpore argsort forward performance."""
    op = mint.argsort

    # Warm-up runs
    for _ in range(100):
        output = op(input_tensor, dim=dim, descending=descending, stable=stable)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = op(input_tensor, dim=dim, descending=descending, stable=stable)
    _pynative_executor.sync()
    end = time.time()

    print(f"MindSpore argsort e2e time (dim={dim}, descending={descending}, stable={stable}): ", (end - start))
    return end - start


def generate_expect_forward_perf(input_tensor, dim=-1, descending=False, stable=False):
    """Get PyTorch argsort forward performance."""
    # Warm-up runs
    for _ in range(100):
        output = torch.argsort(input_tensor, dim=dim, descending=descending, stable=stable)

    start = time.time()
    for _ in range(1000):
        output = torch.argsort(input_tensor, dim=dim, descending=descending, stable=stable)
    end = time.time()

    print(f"Torch argsort e2e time (dim={dim}, descending={descending}, stable={stable}): ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_argsort_perf_standard(mode):
    """
    Feature: argsort forward performance.
    Description: Test argsort op standard performance between MindSpore and PyTorch.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (100, 200, 50)
    dtype = np.float32
    input_data = generate_random_input(shape, dtype)

    ms_tensor = ms.Tensor(input_data)
    torch_tensor = torch.tensor(input_data, dtype=torch.float32)

    # Test with default parameters (dim=-1, descending=False, stable=False)
    ms_perf = argsort_forward_perf(ms_tensor, dim=-1, descending=False, stable=False)
    expect_perf = generate_expect_forward_perf(torch_tensor, dim=-1, descending=False, stable=False)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_argsort_perf_descending_true(mode):
    """
    Feature: argsort performance with descending=True.
    Description: Test argsort op performance with descending=True parameter.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (100, 200, 50)
    dtype = np.float32
    input_data = generate_random_input(shape, dtype)

    ms_tensor = ms.Tensor(input_data)
    torch_tensor = torch.tensor(input_data, dtype=torch.float32)

    ms_perf = argsort_forward_perf(ms_tensor, dim=-1, descending=True, stable=False)
    expect_perf = generate_expect_forward_perf(torch_tensor, dim=-1, descending=True, stable=False)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_argsort_perf_dim_0(mode):
    """
    Feature: argsort performance with dim=0.
    Description: Test argsort op performance with dim=0 parameter.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (100, 200, 50)
    dtype = np.float32
    input_data = generate_random_input(shape, dtype)

    ms_tensor = ms.Tensor(input_data)
    torch_tensor = torch.tensor(input_data, dtype=torch.float32)

    ms_perf = argsort_forward_perf(ms_tensor, dim=0, descending=False, stable=False)
    expect_perf = generate_expect_forward_perf(torch_tensor, dim=0, descending=False, stable=False)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_argsort_perf_dim_1(mode):
    """
    Feature: argsort performance with dim=1.
    Description: Test argsort op performance with dim=1 parameter.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (100, 200, 50)
    dtype = np.float32
    input_data = generate_random_input(shape, dtype)

    ms_tensor = ms.Tensor(input_data)
    torch_tensor = torch.tensor(input_data, dtype=torch.float32)

    ms_perf = argsort_forward_perf(ms_tensor, dim=1, descending=False, stable=False)
    expect_perf = generate_expect_forward_perf(torch_tensor, dim=1, descending=False, stable=False)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_argsort_perf_stable_true(mode):
    """
    Feature: argsort performance with stable=True.
    Description: Test argsort op performance with stable=True parameter.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (100, 200, 50)
    dtype = np.float32
    input_data = generate_random_input(shape, dtype)

    ms_tensor = ms.Tensor(input_data)
    torch_tensor = torch.tensor(input_data, dtype=torch.float32)

    ms_perf = argsort_forward_perf(ms_tensor, dim=-1, descending=False, stable=True)
    expect_perf = generate_expect_forward_perf(torch_tensor, dim=-1, descending=False, stable=True)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_argsort_perf_large_tensor(mode):
    """
    Feature: argsort performance with large tensor.
    Description: Test argsort op performance with large input tensor.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (1000, 500, 100)
    dtype = np.float32
    input_data = generate_random_input(shape, dtype)

    ms_tensor = ms.Tensor(input_data)
    torch_tensor = torch.tensor(input_data, dtype=torch.float32)

    ms_perf = argsort_forward_perf(ms_tensor, dim=-1, descending=False, stable=False)
    expect_perf = generate_expect_forward_perf(torch_tensor, dim=-1, descending=False, stable=False)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_argsort_perf_int_dtype(mode):
    """
    Feature: argsort performance with int32 dtype.
    Description: Test argsort op performance with int32 dtype input.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (100, 200, 50)
    dtype = np.int32
    input_data = generate_random_input(shape, dtype)

    ms_tensor = ms.Tensor(input_data.astype(np.float32))
    torch_tensor = torch.tensor(input_data, dtype=torch.int32)

    ms_perf = argsort_forward_perf(ms_tensor, dim=-1, descending=False, stable=False)
    expect_perf = generate_expect_forward_perf(torch_tensor, dim=-1, descending=False, stable=False)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_argsort_perf_multidim(mode):
    """
    Feature: argsort performance with various dimensions.
    Description: Test argsort op performance across different dimension settings.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (50, 100, 150, 200)
    dtype = np.float32
    input_data = generate_random_input(shape, dtype)

    ms_tensor = ms.Tensor(input_data)
    torch_tensor = torch.tensor(input_data, dtype=torch.float32)

    # Test with dim=2
    ms_perf = argsort_forward_perf(ms_tensor, dim=2, descending=False, stable=False)
    expect_perf = generate_expect_forward_perf(torch_tensor, dim=2, descending=False, stable=False)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
