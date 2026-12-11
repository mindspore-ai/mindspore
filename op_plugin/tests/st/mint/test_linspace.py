#!/usr/bin/env python3
# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
""" linspace op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch


def generate_expect_forward_output(start, end, steps, dtype=None):
    """Generate expected output using PyTorch linspace."""
    if dtype is None:
        return torch.linspace(start, end, steps)
    if dtype == ms.float16:
        torch_dtype = torch.float16
    elif dtype == ms.float32:
        torch_dtype = torch.float32
    elif dtype == ms.float64:
        torch_dtype = torch.float64
    else:
        torch_dtype = None
    return torch.linspace(start, end, steps, dtype=torch_dtype)


def linspace_forward_func(start, end, steps, dtype=None):
    """Forward function for mint.linspace."""
    if dtype is None:
        return mint.linspace(start, end, steps)
    return mint.linspace(start, end, steps, dtype=dtype)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [None, ms.float32])
def test_linspace_std(mode, dtype):
    """
    Feature: pyboost function.
    Description: test function linspace.
    Expectation: expect correct result.
    """
    np.random.seed(0)
    start = float(np.random.uniform(-10.0, 0.0))
    end = float(np.random.uniform(0.1, 10.0))
    steps = int(np.random.randint(2, 100))

    expect = generate_expect_forward_output(start, end, steps, dtype)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linspace_forward_func(start, end, steps, dtype)
    else:
        output = jit(
            linspace_forward_func,
            backend="ms_backend",
            jit_level="O0",
        )(start, end, steps, dtype)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [ms.float16, ms.float32, ms.float64])
def test_linspace_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for linspace operator.
    Description: test linspace with various floating dtypes.
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(1)
    start = float(np.random.uniform(-100.0, -1.0))
    end = float(np.random.uniform(1.0, 100.0))
    steps = int(np.random.randint(2, 50))

    expect = generate_expect_forward_output(start, end, steps, dtype)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linspace_forward_func(start, end, steps, dtype)
    else:
        output = jit(
            linspace_forward_func,
            backend="ms_backend",
            jit_level="O0",
        )(start, end, steps, dtype)

    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        rtol=2e-6,
        atol=2e-6,
        equal_nan=True,
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_linspace_reverse_interval(mode):
    """
    Feature: reverse interval support for linspace.
    Description: test linspace when start is greater than end.
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(2)
    start = float(np.random.uniform(1.0, 10.0))
    end = float(np.random.uniform(-10.0, -1.0))
    steps = int(np.random.randint(2, 100))

    expect = generate_expect_forward_output(start, end, steps, ms.float32)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linspace_forward_func(start, end, steps, ms.float32)
    else:
        output = jit(
            linspace_forward_func,
            backend="ms_backend",
            jit_level="O0",
        )(start, end, steps, ms.float32)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "start_end_pair",
    [
        (0.0, 1.0),
        (-1.0, 0.0),
        (-5.0, 5.0),
        (-1e3, 1e3),
        (-1e-5, 1e-5),
    ],
)
def test_linspace_numeric_ranges(mode, start_end_pair):
    """
    Feature: numeric range coverage for linspace.
    Description: test linspace with different numeric ranges.
    Expectation: results match PyTorch implementation.
    """
    start, end = start_end_pair
    steps = 50

    expect = generate_expect_forward_output(start, end, steps, ms.float32)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linspace_forward_func(start, end, steps, ms.float32)
    else:
        output = jit(
            linspace_forward_func,
            backend="ms_backend",
            jit_level="O0",
        )(start, end, steps, ms.float32)

    # Check endpoints and overall values
    out_np = output.asnumpy()
    expect_np = expect.detach().numpy()
    allclose_nparray(expect_np, out_np, equal_nan=True)
    assert out_np.shape[0] == steps
    assert np.allclose(out_np[0], start)
    assert np.allclose(out_np[-1], end)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "start, end",
    [
        (float("nan"), 1.0),
        (0.0, float("nan")),
        (float("inf"), 1.0),
        (-float("inf"), -1.0),
    ],
)
def test_linspace_special_values(mode, start, end):
    """
    Feature: special value handling for linspace.
    Description: test linspace with nan and inf endpoints.
    Expectation: results match PyTorch implementation.
    """
    steps = 10

    expect = generate_expect_forward_output(start, end, steps, ms.float32)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linspace_forward_func(start, end, steps, ms.float32)
    else:
        output = jit(
            linspace_forward_func,
            backend="ms_backend",
            jit_level="O0",
        )(start, end, steps, ms.float32)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
