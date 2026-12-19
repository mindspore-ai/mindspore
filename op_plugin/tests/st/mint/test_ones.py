# Copyright 2024 Huawei Technologies Co., Ltd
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
""" ones op test case """
# pylint: disable=unused-variable
# pylint: disable=W0622
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch

np.random.seed(42)


def generate_random_input(size):
    """Generate test data."""
    return size


def generate_expect_forward_output(size, dtype):
    """Generate test data."""
    return torch.ones(size, dtype=dtype)


def ones_forward_func(size, dtype):
    """get ms op forward performance"""
    return mint.ones(size, dtype=dtype)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ones_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function ones.
    Expectation: expect correct result.
    """
    size = (2, 3, 4)
    expect = generate_expect_forward_output(size, torch.float16)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = ones_forward_func(size, ms.float16)
    else:
        output = (jit(ones_forward_func, backend="ms_backend",
                      jit_level="O0"))(size, ms.float16)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    (ms.float16, torch.float16),
    (ms.float32, torch.float32),
    (ms.float64, torch.float64),
])
def test_ones_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for ones operator.
    Description: test ones with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype, torch_dtype = dtype
    size = (2, 3, 4)
    expect = generate_expect_forward_output(size, torch_dtype)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = ones_forward_func(size, ms_dtype)
    else:
        output = (jit(ones_forward_func, backend="ms_backend",
                      jit_level="O0"))(size, ms_dtype)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('size', [
    (),  # 0D
    (1,),  # 1D
    (2, 3),  # 2D
    (2, 3, 4),  # 3D
    (2, 2, 3, 4),  # 4D
    (2, 2, 2, 3, 4),  # 5D
    (2, 1, 2, 2, 3, 4),  # 6D
    (1, 2, 1, 2, 2, 3, 4),  # 7D
    (2, 1, 2, 1, 2, 2, 3, 4),  # 8D
])
def test_ones_dimensions(mode, size):
    """
    Feature: dimension coverage for ones operator.
    Description: test ones with 0D to 8D outputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    expect = generate_expect_forward_output(size, torch.float32)

    if mode == 'pynative':
        output = ones_forward_func(size, ms.float32)
    else:
        output = (jit(ones_forward_func, backend="ms_backend",
                      jit_level="O0"))(size, ms.float32)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_ones_empty_size(mode):
    """
    Feature: empty tensor support for ones operator.
    Description: test ones with empty sizes.
    Expectation: results match PyTorch implementation.
    """
    sizes = [(0,), (2, 0), (0, 3, 4)]

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    for size in sizes:
        expect = torch.ones(size, dtype=torch.float32)

        if mode == 'pynative':
            output = ones_forward_func(size, ms.float32)
        else:
            output = (jit(ones_forward_func, backend="ms_backend",
                          jit_level="O0"))(size, ms.float32)

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)
