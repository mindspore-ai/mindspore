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
""" normal_ op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate random input data."""
    return np.random.randn(*shape).astype(dtype)


def normal__forward_func(x, mean=0.0, std=1.0, generator=None):
    """MindSpore forward function for normal_."""
    x = x * 1
    if generator is None:
        x.normal_(mean, std)
        return x
    x.normal_(mean, std, generator=generator)
    return x


def generate_expect_distribution(shape, mean, std, dtype):
    """Generate expected distribution statistics using MindSpore normal_."""
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor(generate_random_input(shape, dtype))
    output = normal__forward_func(x, mean, std)
    data = output.asnumpy()
    return data.mean(), data.std()


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_normal__shape_and_dtype(mode):
    """
    Feature: standard forward features for normal_.
    Description: test function normal_ with basic shape and dtype.
    Expectation: expect correct dtype and shape.
    """
    shape = (4, 5)
    dtype = np.float32
    x_np = generate_random_input(shape, dtype)
    ms_x = ms.Tensor(x_np)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = normal__forward_func(ms_x, 0.0, 1.0)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        output = jit(
            normal__forward_func,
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
def test_normal__distribution(mode):
    """
    Feature: distribution check for normal_.
    Description: test that samples roughly follow normal distribution.
    Expectation: sample mean and std are close to configured values.
    """

    shape = (1000, 1000)
    target_mean = 1.5
    target_std = 2.0
    dtype = np.float32

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        x = ms.Tensor(generate_random_input(shape, dtype))
        output = normal__forward_func(x, target_mean, target_std)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        x = ms.Tensor(generate_random_input(shape, dtype))
        output = jit(
            normal__forward_func,
            backend="ms_backend",
            jit_level="O0",
        )(x, target_mean, target_std, None)

    data = output.asnumpy()
    sample_mean = data.mean()
    sample_std = data.std()

    assert np.allclose(sample_mean, target_mean, atol=0.1)
    assert np.allclose(sample_std, target_std, atol=0.1)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_normal__randomness_and_seed(mode):
    """
    Feature: randomness and seed behavior for normal_.
    Description: test randomness and seed/state reproducibility for normal_.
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
    output1 = normal__forward_func(x1)
    output2 = normal__forward_func(x2)
    assert (output1.asnumpy() != output2.asnumpy()).any()

    ms.manual_seed(123456)
    x3 = ms.Tensor(generate_random_input(shape, np.float32))
    output3 = normal__forward_func(x3)
    ms.manual_seed(123456)
    state = ms.get_rng_state()
    x4 = ms.Tensor(generate_random_input(shape, np.float32))
    output4 = normal__forward_func(x4)
    allclose_nparray(output3.asnumpy(), output4.asnumpy(), equal_nan=True)

    ms.set_rng_state(state)
    x5 = ms.Tensor(generate_random_input(shape, np.float32))
    output5 = normal__forward_func(x5)
    allclose_nparray(output4.asnumpy(), output5.asnumpy(), equal_nan=True)

    # generator as input
    gen = ms.Generator()
    x6 = ms.Tensor(generate_random_input(shape, np.float32))
    x7 = ms.Tensor(generate_random_input(shape, np.float32))
    output6 = normal__forward_func(x6, generator=gen)
    output7 = normal__forward_func(x7, generator=gen)
    assert (output6.asnumpy() != output7.asnumpy()).any()

    gen.manual_seed(123456)
    x8 = ms.Tensor(generate_random_input(shape, np.float32))
    output8 = normal__forward_func(x8, generator=gen)
    gen.manual_seed(123456)
    state_gen = gen.get_state()
    x9 = ms.Tensor(generate_random_input(shape, np.float32))
    output9 = normal__forward_func(x9, generator=gen)
    allclose_nparray(output8.asnumpy(), output9.asnumpy(), equal_nan=True)

    gen.set_state(state_gen)
    x10 = ms.Tensor(generate_random_input(shape, np.float32))
    output10 = normal__forward_func(x10, generator=gen)
    allclose_nparray(output9.asnumpy(), output10.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_normal__dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for normal_.
    Description: test normal_ with various floating dtypes.
    Expectation: results have correct shape and dtype and reasonable statistics.
    """

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (100, 100)
    x_np = generate_random_input(shape, dtype)
    ms_x = ms.Tensor(x_np)
    output = normal__forward_func(ms_x, 0.0, 1.0)

    assert output.shape == shape
    assert output.dtype == ms_x.dtype

    data = output.asnumpy().astype(np.float32)
    sample_mean = data.mean()
    sample_std = data.std()
    assert np.allclose(sample_mean, 0.0, atol=0.2)
    assert np.allclose(sample_std, 1.0, atol=0.3)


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
def test_normal__dimensions(mode, shape):
    """
    Feature: dimension coverage for normal_ operator.
    Description: test normal_ with 0D to 8D inputs.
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
        output = normal__forward_func(ms_x)
    else:
        output = jit(
            normal__forward_func,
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
def test_normal__empty_tensor(mode):
    """
    Feature: empty tensor handling for normal_ operator.
    Description: test normal_ with empty tensor inputs.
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
            output = normal__forward_func(ms_x)
        else:
            output = jit(
                normal__forward_func,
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
def test_normal__zero_std(mode):
    """
    Feature: zero std behavior for normal_.
    Description: test that std=0.0 produces values close to mean.
    Expectation: output values are almost constant around mean.
    """

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (64, 64)
    mean = 2.5
    std = 0.0
    x_np = generate_random_input(shape, np.float32)
    ms_x = ms.Tensor(x_np)

    if mode == "pynative":
        output = normal__forward_func(ms_x, mean, std)
    else:
        output = jit(
            normal__forward_func,
            backend="ms_backend",
            jit_level="O0",
        )(ms_x, mean, std, None)

    data = output.asnumpy()
    assert np.allclose(data, mean, atol=1e-3)
