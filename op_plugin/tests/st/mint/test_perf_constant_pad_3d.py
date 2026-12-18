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
""" constant_pad_3d op performance test case """
# pylint: disable=unused-variable,not-callable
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
    return np.random.uniform(-1, 1, shape).astype(dtype)


def constant_pad_3d_forward_perf(input_tensor, padding, value):
    """get ms op forward performance"""
    for _ in range(1000):
        _ = mint.nn.functional.pad(input_tensor, padding, mode='constant',
                                   value=value)

    _pynative_executor.sync()
    start = time.time()
    for _ in range(1000):
        _ = mint.nn.functional.pad(input_tensor, padding, mode='constant',
                                   value=value)
    _pynative_executor.sync()
    end = time.time()

    print("MindSpore constant_pad_3d e2e time: ", (end - start))
    return end - start


def generate_expect_forward_perf(input_tensor, padding, value):
    """get torch op forward performance"""
    print("================shape: ", input_tensor.shape)

    for _ in range(1000):
        _ = torch.nn.functional.pad(
            input_tensor, padding, mode='constant', value=value)

    start = time.time()
    for _ in range(1000):
        _ = torch.nn.functional.pad(
            input_tensor, padding, mode='constant', value=value)
    end = time.time()

    print("Torch constant_pad_3d e2e time: ", end - start)
    return end - start


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_constant_pad_3d_perf(mode):
    """
    Feature: constant_pad_3d forward performance.
    Description: test constant_pad_3d op performance between MindSpore
                 and PyTorch.
    Expectation: MindSpore performance is within 110% of PyTorch
                 performance.
    """
    ms.set_device("CPU")
    shape = (2, 3, 8, 8, 8)
    padding = (1, 1, 2, 2, 2, 2)
    value = 0.0

    input_np = generate_random_input(shape, np.float32)
    ms_perf = constant_pad_3d_forward_perf(
        ms.Tensor(input_np), padding, value)
    expect_perf = generate_expect_forward_perf(
        torch.Tensor(input_np), padding, value)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('shape', [
    (2, 3, 8, 8, 8),
    (4, 3, 16, 16, 16),
])
def test_constant_pad_3d_perf_shapes(mode, shape):
    """
    Feature: constant_pad_3d forward performance with different shapes.
    Description: test constant_pad_3d op performance with various tensor shapes.
    Expectation: MindSpore performance is within 110% of PyTorch
                 performance.
    """
    ms.set_device("CPU")
    padding = (1, 1, 2, 2, 2, 2)
    value = 0.0

    input_np = generate_random_input(shape, np.float32)
    ms_perf = constant_pad_3d_forward_perf(
        ms.Tensor(input_np), padding, value)
    expect_perf = generate_expect_forward_perf(
        torch.Tensor(input_np), padding, value)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('padding', [
    (0, 0, 0, 0, 0, 0),
    (1, 1, 1, 1, 1, 1),
    (2, 2, 2, 2, 2, 2),
])
def test_constant_pad_3d_perf_padding(mode, padding):
    """
    Feature: constant_pad_3d forward performance with different padding.
    Description: test constant_pad_3d op performance with various padding values.
    Expectation: MindSpore performance is within 110% of PyTorch
                 performance.
    """
    ms.set_device("CPU")
    shape = (2, 3, 8, 8, 8)
    value = 0.0

    input_np = generate_random_input(shape, np.float32)
    ms_perf = constant_pad_3d_forward_perf(
        ms.Tensor(input_np), padding, value)
    expect_perf = generate_expect_forward_perf(
        torch.Tensor(input_np), padding, value)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_constant_pad_3d_perf_dtype(mode, dtype):
    """
    Feature: constant_pad_3d forward performance with different dtypes.
    Description: test constant_pad_3d op performance with float32 and float64.
    Expectation: MindSpore performance is within 110% of PyTorch
                 performance.
    """
    ms.set_device("CPU")
    shape = (2, 3, 8, 8, 8)
    padding = (1, 1, 2, 2, 2, 2)
    value = 0.0

    input_np = generate_random_input(shape, dtype)
    ms_perf = constant_pad_3d_forward_perf(
        ms.Tensor(input_np), padding, value)
    expect_perf = generate_expect_forward_perf(
        torch.Tensor(input_np.astype(np.float32)), padding, value)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='unessential')
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('value', [
    0.0,
    1.0,
    -1.0,
    100.0,
])
def test_constant_pad_3d_perf_values(mode, value):
    """
    Feature: constant_pad_3d forward performance with different padding values.
    Description: test constant_pad_3d op performance with different constant values.
    Expectation: MindSpore performance is within 110% of PyTorch
                 performance.
    """
    ms.set_device("CPU")
    shape = (2, 3, 8, 8, 8)
    padding = (1, 1, 2, 2, 2, 2)

    input_np = generate_random_input(shape, np.float32)
    ms_perf = constant_pad_3d_forward_perf(
        ms.Tensor(input_np), padding, value)
    expect_perf = generate_expect_forward_perf(
        torch.Tensor(input_np), padding, value)
    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()


if __name__ == '__main__':
    test_constant_pad_3d_perf('pynative')
    test_constant_pad_3d_perf_shapes('pynative', (2, 3, 8, 8, 8))
    test_constant_pad_3d_perf_padding('pynative', (1, 1, 2, 2, 2, 2))
    test_constant_pad_3d_perf_dtype('pynative', np.float32)
    test_constant_pad_3d_perf_values('pynative', 0.0)
