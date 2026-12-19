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
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
# either express or implied. See the License for the specific
# language governing permissions and limitations under the
# License.
# ============================================================================
""" uniform_ op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate random input data."""
    return np.random.randn(*shape).astype(dtype)


def uniform__forward_func(x, from_=0.0, to=1.0, generator=None):
    """MindSpore forward function for uniform_."""
    x = x * 1
    if generator is None:
        x.uniform_(from_, to)
        return x
    x.uniform_(from_, to, generator=generator)
    return x


def generate_expect_distribution(shape, low, high, dtype):
    """Generate expected distribution statistics using MindSpore uniform_."""
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor(generate_random_input(shape, dtype))
    output = uniform__forward_func(x, low, high)
    data = output.asnumpy()
    return data.mean(), data.std()


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_uniform__shape_and_dtype(mode):
    """
    Feature: standard forward features for uniform_.
    Description: test function uniform_ with basic shape and dtype.
    Expectation: expect correct dtype and shape.
    """
    shape = (4, 5)
    dtype = np.float32
    x_np = generate_random_input(shape, dtype)
    ms_x = ms.Tensor(x_np)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = uniform__forward_func(ms_x, 0.0, 1.0)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        output = jit(
            uniform__forward_func,
            backend="ms_backend",
            jit_level="O0",
        )(ms_x, 0.0, 1.0, None)

    assert output.shape == shape
    assert output.dtype == ms.float32


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_uniform__distribution(mode):
    """
    Feature: distribution check for uniform_.
    Description: test that samples roughly follow uniform distribution.
    Expectation: sample mean and std are close to configured values.
    """

    shape = (1000, 1000)
    low = -1.5
    high = 2.5
    dtype = np.float32

    expected_mean = (low + high) / 2.0
    expected_std = (high - low) / np.sqrt(12.0)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        x = ms.Tensor(generate_random_input(shape, dtype))
        output = uniform__forward_func(x, low, high)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        x = ms.Tensor(generate_random_input(shape, dtype))
        output = jit(
            uniform__forward_func,
            backend="ms_backend",
            jit_level="O0",
        )(x, low, high, None)

    data = output.asnumpy()
    sample_mean = data.mean()
    sample_std = data.std()

    assert np.allclose(sample_mean, expected_mean, atol=0.05)
    assert np.allclose(sample_std, expected_std, atol=0.05)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_uniform__randomness_and_seed(mode):
    """
    Feature: randomness and seed behavior for uniform_.
    Description: test randomness and seed/state reproducibility for uniform_.
    Expectation: randomness and reproducibility behavior are correct.
    """

    shape = (2, 3)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # default generator
    x1 = ms.Tensor(generate_random_input(shape, np.float32))
    x2 = ms.Tensor(generate_random_input(shape, np.float32))
    output1 = uniform__forward_func(x1)
    output2 = uniform__forward_func(x2)
    assert (output1.asnumpy() != output2.asnumpy()).any()

    ms.manual_seed(123456)
    x3 = ms.Tensor(generate_random_input(shape, np.float32))
    output3 = uniform__forward_func(x3)
    ms.manual_seed(123456)
    state = ms.get_rng_state()
    x4 = ms.Tensor(generate_random_input(shape, np.float32))
    output4 = uniform__forward_func(x4)
    allclose_nparray(output3.asnumpy(), output4.asnumpy(), equal_nan=True)

    ms.set_rng_state(state)
    x5 = ms.Tensor(generate_random_input(shape, np.float32))
    output5 = uniform__forward_func(x5)
    allclose_nparray(output4.asnumpy(), output5.asnumpy(), equal_nan=True)

    # generator as input
    gen = ms.Generator()
    x6 = ms.Tensor(generate_random_input(shape, np.float32))
    x7 = ms.Tensor(generate_random_input(shape, np.float32))
    output6 = uniform__forward_func(x6, generator=gen)
    output7 = uniform__forward_func(x7, generator=gen)
    assert (output6.asnumpy() != output7.asnumpy()).any()

    gen.manual_seed(123456)
    x8 = ms.Tensor(generate_random_input(shape, np.float32))
    output8 = uniform__forward_func(x8, generator=gen)
    gen.manual_seed(123456)
    state_gen = gen.get_state()
    x9 = ms.Tensor(generate_random_input(shape, np.float32))
    output9 = uniform__forward_func(x9, generator=gen)
    allclose_nparray(output8.asnumpy(), output9.asnumpy(), equal_nan=True)

    gen.set_state(state_gen)
    x10 = ms.Tensor(generate_random_input(shape, np.float32))
    output10 = uniform__forward_func(x10, generator=gen)
    allclose_nparray(output9.asnumpy(), output10.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_uniform__dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for uniform_.
    Description: test uniform_ with various floating dtypes.
    Expectation: results have correct shape and dtype and reasonable stats.
    """

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (100, 100)
    x_np = generate_random_input(shape, dtype)
    ms_x = ms.Tensor(x_np)
    low = -0.5
    high = 1.5
    output = uniform__forward_func(
        ms_x,
        low,
        high,
    )

    assert output.shape == shape
    assert output.dtype == ms_x.dtype

    data = output.asnumpy().astype(np.float32)
    sample_mean = data.mean()
    sample_std = data.std()
    expected_mean = (low + high) / 2.0
    expected_std = (high - low) / np.sqrt(12.0)
    assert np.allclose(sample_mean, expected_mean, atol=0.2)
    assert np.allclose(sample_std, expected_std, atol=0.3)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape",
    [
        (),  # 0D
        (1,),  # 1D
        (2, 3),  # 2D
        (2, 3, 4),  # 3D
        (2, 2, 3, 4),  # 4D
        (2, 2, 2, 3, 4),  # 5D
        (2, 1, 2, 2, 3, 4),  # 6D
        (1, 2, 1, 2, 2, 3, 4),  # 7D
        (2, 1, 2, 1, 2, 2, 3, 4),  # 8D
    ],
)
def test_uniform__dimensions(mode, shape):
    """
    Feature: dimension coverage for uniform_ operator.
    Description: test uniform_ with 0D to 8D inputs.
    Expectation: output shape is consistent with input.
    """

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    if shape == ():
        x_np = np.array(np.random.randn(), dtype=dtype)
    else:
        x_np = generate_random_input(shape, dtype)
    ms_x = ms.Tensor(x_np)

    if mode == "pynative":
        output = uniform__forward_func(ms_x)
    else:
        output = jit(
            uniform__forward_func,
            backend="ms_backend",
            jit_level="O0",
        )(ms_x, 0.0, 1.0, None)

    assert output.shape == shape


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_uniform__empty_tensor(mode):
    """
    Feature: empty tensor handling for uniform_ operator.
    Description: test uniform_ with empty tensor inputs.
    Expectation: output shapes are consistent and no crashes.
    """

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x_np = generate_random_input(shape, dtype)
        ms_x = ms.Tensor(x_np)
        if mode == "pynative":
            output = uniform__forward_func(ms_x)
        else:
            output = jit(
                uniform__forward_func,
                backend="ms_backend",
                jit_level="O0",
            )(ms_x, 0.0, 1.0, None)
        assert output.shape == shape


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_uniform__degenerate_range(mode):
    """
    Feature: zero width range behavior for uniform_.
    Description: test that from_ == to produces values close to that constant.
    Expectation: output values are almost constant around the given value.
    """

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (64, 64)
    value = 2.5
    x_np = generate_random_input(shape, np.float32)
    ms_x = ms.Tensor(x_np)

    if mode == "pynative":
        output = uniform__forward_func(ms_x, value, value)
    else:
        output = jit(
            uniform__forward_func,
            backend="ms_backend",
            jit_level="O0",
        )(ms_x, value, value, None)

    data = output.asnumpy()
    assert np.allclose(data, value, atol=1e-3)
