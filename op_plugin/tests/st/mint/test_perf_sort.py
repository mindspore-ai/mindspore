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
"""sort op performance test case"""
# pylint: disable=unused-variable
# pylint: disable=W0622,W0613
import time
import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import mint, ops
from mindspore.common.api import _pynative_executor
from tests.utils.mark_utils import arg_mark
from tests.utils.test_op_utils import BACKGROUND_NOISE


def generate_random_input(shape, dtype):
    """Generate test data."""
    if dtype in [np.int32, np.int64]:
        return np.random.randint(-100, 100, size=shape).astype(dtype)
    return np.random.uniform(-10, 10, size=shape).astype(dtype)


def sort_forward_perf(input_tensor, dim=-1, descending=False, stable=False):
    """Get MindSpore sort forward performance."""
    for _ in range(100):
        output = mint.sort(input_tensor, dim=dim, descending=descending, stable=stable)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        output = mint.sort(input_tensor, dim=dim, descending=descending, stable=stable)
    _pynative_executor.sync()
    end = time.time()

    print(
        f"MindSpore sort e2e time (dim={dim}, descending={descending}, stable={stable}): "
        f"{end - start}"
    )
    return end - start


def generate_expect_forward_perf(input_tensor, dim=-1, descending=False, stable=False):
    """Get PyTorch sort forward performance."""
    for _ in range(100):
        output = torch.sort(input_tensor, dim=dim, descending=descending, stable=stable)
    start = time.time()
    for _ in range(1000):
        output = torch.sort(input_tensor, dim=dim, descending=descending, stable=stable)
    end = time.time()

    print(
        f"Torch sort e2e time (dim={dim}, descending={descending}, stable={stable}): "
        f"{end - start}"
    )
    return end - start


def sort_backward_perf(input_tensor, grad_values_tensor, dim=-1, descending=False, stable=False):
    """Get MindSpore sort backward (gradient through values) performance."""
    def backward_fn(x, gv):
        def values_only(x_in):
            return mint.sort(x_in, dim=dim, descending=descending, stable=stable)[0]
        grad_net = ops.grad(values_only, (0,), sens_param=True)
        return grad_net(x, gv)
    for _ in range(100):
        _ = backward_fn(input_tensor, grad_values_tensor)
    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = backward_fn(input_tensor, grad_values_tensor)
    _pynative_executor.sync()
    end = time.time()
    print(f"MindSpore sort backward e2e time: {end - start}")
    return end - start


def generate_expect_backward_perf(
    input_tensor, grad_values_tensor, dim=-1, descending=False, stable=False
):
    """Get PyTorch sort backward performance."""
    input_tensor = input_tensor.requires_grad_(True)
    for _ in range(100):
        values, _ = torch.sort(
            input_tensor, dim=dim, descending=descending, stable=stable
        )
        values.backward(grad_values_tensor)
        input_tensor.grad.zero_()
    start = time.time()
    for _ in range(1000):
        values, _ = torch.sort(
            input_tensor, dim=dim, descending=descending, stable=stable
        )
        values.backward(grad_values_tensor)
        input_tensor.grad.zero_()
    end = time.time()
    print(f"Torch sort backward e2e time: {end - start}")
    return end - start


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_sort_perf_backward(mode):
    """
    Feature: sort backward performance (SKILL: Backward kernel total time < 1.1x pytorch_cpu).
    Description: Test sort backward (gradient through values) vs PyTorch.
    Expectation: MindSpore backward time within 110% of PyTorch.
    """
    shape = (100, 200, 50)
    dtype = np.float32
    input_data = generate_random_input(shape, dtype)
    grad_values_data = np.ones(shape, dtype=dtype)
    dim = -1
    descending = False
    stable = False
    ms_tensor = ms.Tensor(input_data)
    ms_grad_values = ms.Tensor(grad_values_data)
    torch_tensor = torch.tensor(input_data, dtype=torch.float32)
    torch_grad_values = torch.tensor(grad_values_data, dtype=torch.float32)
    ms_perf = sort_backward_perf(
        ms_tensor, ms_grad_values, dim=dim, descending=descending, stable=stable
    )
    expect_perf = generate_expect_backward_perf(
        torch_tensor, torch_grad_values, dim=dim, descending=descending, stable=stable
    )
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_sort_perf_standard(mode):
    """
    Feature: sort forward performance.
    Description: Test sort op standard performance between MindSpore and PyTorch.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (100, 200, 50)
    dtype = np.float32
    input_data = generate_random_input(shape, dtype)
    ms_tensor = ms.Tensor(input_data)
    torch_tensor = torch.tensor(input_data, dtype=torch.float32)
    ms_perf = sort_forward_perf(ms_tensor, dim=-1, descending=False, stable=False)
    expect_perf = generate_expect_forward_perf(
        torch_tensor, dim=-1, descending=False, stable=False
    )
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_sort_perf_descending_true(mode):
    """
    Feature: sort performance with descending=True.
    Description: Test sort op performance with descending=True parameter.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (100, 200, 50)
    dtype = np.float32
    input_data = generate_random_input(shape, dtype)
    ms_tensor = ms.Tensor(input_data)
    torch_tensor = torch.tensor(input_data, dtype=torch.float32)
    ms_perf = sort_forward_perf(ms_tensor, dim=-1, descending=True, stable=False)
    expect_perf = generate_expect_forward_perf(
        torch_tensor, dim=-1, descending=True, stable=False
    )
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_sort_perf_dim_0(mode):
    """
    Feature: sort performance with dim=0.
    Description: Test sort op performance with dim=0 parameter.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (100, 200, 50)
    dtype = np.float32
    input_data = generate_random_input(shape, dtype)
    ms_tensor = ms.Tensor(input_data)
    torch_tensor = torch.tensor(input_data, dtype=torch.float32)
    ms_perf = sort_forward_perf(ms_tensor, dim=0, descending=False, stable=False)
    expect_perf = generate_expect_forward_perf(
        torch_tensor, dim=0, descending=False, stable=False
    )
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_sort_perf_dim_1(mode):
    """
    Feature: sort performance with dim=1.
    Description: Test sort op performance with dim=1 parameter.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (100, 200, 50)
    dtype = np.float32
    input_data = generate_random_input(shape, dtype)
    ms_tensor = ms.Tensor(input_data)
    torch_tensor = torch.tensor(input_data, dtype=torch.float32)
    ms_perf = sort_forward_perf(ms_tensor, dim=1, descending=False, stable=False)
    expect_perf = generate_expect_forward_perf(
        torch_tensor, dim=1, descending=False, stable=False
    )
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_sort_perf_stable_true(mode):
    """
    Feature: sort performance with stable=True.
    Description: Test sort op performance with stable=True parameter.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (100, 200, 50)
    dtype = np.float32
    input_data = generate_random_input(shape, dtype)
    ms_tensor = ms.Tensor(input_data)
    torch_tensor = torch.tensor(input_data, dtype=torch.float32)
    ms_perf = sort_forward_perf(ms_tensor, dim=-1, descending=False, stable=True)
    expect_perf = generate_expect_forward_perf(
        torch_tensor, dim=-1, descending=False, stable=True
    )
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_sort_perf_large_tensor(mode):
    """
    Feature: sort performance with large tensor.
    Description: Test sort op performance with large input tensor.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (1000, 500, 100)
    dtype = np.float32
    input_data = generate_random_input(shape, dtype)
    ms_tensor = ms.Tensor(input_data)
    torch_tensor = torch.tensor(input_data, dtype=torch.float32)
    ms_perf = sort_forward_perf(ms_tensor, dim=-1, descending=False, stable=False)
    expect_perf = generate_expect_forward_perf(
        torch_tensor, dim=-1, descending=False, stable=False
    )
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_sort_perf_int_dtype(mode):
    """
    Feature: sort performance with int32 dtype.
    Description: Test sort op performance with int32 dtype input.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (100, 200, 50)
    dtype = np.int32
    input_data = generate_random_input(shape, dtype)
    ms_tensor = ms.Tensor(input_data, dtype=ms.int32)
    torch_tensor = torch.tensor(input_data, dtype=torch.int32)
    ms_perf = sort_forward_perf(ms_tensor, dim=-1, descending=False, stable=False)
    expect_perf = generate_expect_forward_perf(
        torch_tensor, dim=-1, descending=False, stable=False
    )
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_sort_perf_multidim(mode):
    """
    Feature: sort performance with various dimensions.
    Description: Test sort op performance across different dimension settings.
    Expectation: MindSpore performance is within 110% of PyTorch performance.
    """
    shape = (50, 100, 150, 200)
    dtype = np.float32
    input_data = generate_random_input(shape, dtype)
    ms_tensor = ms.Tensor(input_data)
    torch_tensor = torch.tensor(input_data, dtype=torch.float32)
    ms_perf = sort_forward_perf(ms_tensor, dim=2, descending=False, stable=False)
    expect_perf = generate_expect_forward_perf(
        torch_tensor, dim=2, descending=False, stable=False
    )
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()
