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
""" bernoulli op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, jit
from tests.utils.mark_utils import arg_mark
import torch


def generate_random_prob(shape, dtype):
    """Generate random probability input data in [0, 1]."""
    return np.random.rand(*shape).astype(dtype)


def bernoulli_forward_func(x):
    """MindSpore forward function for bernoulli."""
    return mint.bernoulli(x)


def generate_expect_forward_output(x):
    """Generate expected output using PyTorch bernoulli."""
    torch_x = torch.from_numpy(x)
    return torch.bernoulli(torch_x)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli_shape_and_dtype(mode):
    """
    Feature: standard forward features for bernoulli.
    Description: test function bernoulli with basic shape and dtype.
    Expectation: expect correct dtype and shape.
    """
    shape = (4, 5)
    dtype = np.float32
    x_np = generate_random_prob(shape, dtype)
    ms_x = ms.Tensor(x_np)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = bernoulli_forward_func(ms_x)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        output = jit(
            bernoulli_forward_func,
            backend="ms_backend",
            jit_level="O0",
        )(ms_x)

    assert output.shape == shape
    assert output.dtype == ms.float32
    # Check values are 0 or 1
    output_np = output.asnumpy()
    assert np.all((output_np == 0) | (output_np == 1))


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli_distribution(mode):
    """
    Feature: distribution check for bernoulli.
    Description: test that samples roughly follow bernoulli distribution.
    Expectation: sample mean is close to input probability.
    """
    shape = (10000,)
    prob = 0.7
    dtype = np.float32
    x_np = np.full(shape, prob, dtype=dtype)
    ms_x = ms.Tensor(x_np)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = bernoulli_forward_func(ms_x)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        output = jit(
            bernoulli_forward_func,
            backend="ms_backend",
            jit_level="O0",
        )(ms_x)

    data = output.asnumpy()
    sample_mean = data.mean()
    # With large sample size, mean should be close to probability
    assert np.allclose(sample_mean, prob, atol=0.02)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_bernoulli_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for bernoulli operator.
    Description: test bernoulli with various floating dtypes.
    Expectation: results have correct shape and dtype, values are 0 or 1.
    Note: float16 is not supported by PyTorch CPU backend for bernoulli.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (100, 100)
    x_np = generate_random_prob(shape, dtype)
    ms_x = ms.Tensor(x_np)

    if mode == "pynative":
        output = bernoulli_forward_func(ms_x)
    else:
        output = jit(
            bernoulli_forward_func,
            backend="ms_backend",
            jit_level="O0",
        )(ms_x)

    assert output.shape == shape
    assert output.dtype == ms_x.dtype
    # Check values are 0 or 1
    output_np = output.asnumpy()
    assert np.all((output_np == 0) | (output_np == 1))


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
def test_bernoulli_dimensions(mode, shape):
    """
    Feature: dimension coverage for bernoulli operator.
    Description: test bernoulli with 0D to 8D inputs.
    Expectation: output shape is consistent with input.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    if shape == ():
        x_np = np.array(0.5, dtype=dtype)
    else:
        x_np = generate_random_prob(shape, dtype)
    ms_x = ms.Tensor(x_np)

    if mode == "pynative":
        output = bernoulli_forward_func(ms_x)
    else:
        output = jit(
            bernoulli_forward_func,
            backend="ms_backend",
            jit_level="O0",
        )(ms_x)

    assert output.shape == shape
    output_np = output.asnumpy()
    assert np.all((output_np == 0) | (output_np == 1))


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli_empty_tensor(mode):
    """
    Feature: empty tensor handling for bernoulli operator.
    Description: test bernoulli with empty tensor inputs.
    Expectation: output shapes are consistent and no crashes.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x_np = generate_random_prob(shape, dtype)
        ms_x = ms.Tensor(x_np)
        if mode == "pynative":
            output = bernoulli_forward_func(ms_x)
        else:
            output = jit(
                bernoulli_forward_func,
                backend="ms_backend",
                jit_level="O0",
            )(ms_x)
        assert output.shape == shape


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli_boundary_probabilities(mode):
    """
    Feature: boundary probability values for bernoulli.
    Description: test bernoulli with probability 0.0 and 1.0.
    Expectation: p=0.0 produces all 0s, p=1.0 produces all 1s.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (64, 64)
    dtype = np.float32

    # Test p=0.0
    x_zero = ms.Tensor(np.zeros(shape, dtype=dtype))
    if mode == "pynative":
        output_zero = bernoulli_forward_func(x_zero)
    else:
        output_zero = jit(
            bernoulli_forward_func,
            backend="ms_backend",
            jit_level="O0",
        )(x_zero)
    assert np.all(output_zero.asnumpy() == 0)

    # Test p=1.0
    x_one = ms.Tensor(np.ones(shape, dtype=dtype))
    if mode == "pynative":
        output_one = bernoulli_forward_func(x_one)
    else:
        output_one = jit(
            bernoulli_forward_func,
            backend="ms_backend",
            jit_level="O0",
        )(x_one)
    assert np.all(output_one.asnumpy() == 1)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli_various_probabilities(mode):
    """
    Feature: various probability values for bernoulli.
    Description: test bernoulli with different probability distributions.
    Expectation: output distribution matches input probabilities.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    test_probs = [0.1, 0.3, 0.5, 0.7, 0.9]

    for prob in test_probs:
        shape = (5000,)
        x_np = np.full(shape, prob, dtype=dtype)
        ms_x = ms.Tensor(x_np)

        if mode == "pynative":
            output = bernoulli_forward_func(ms_x)
        else:
            output = jit(
                bernoulli_forward_func,
                backend="ms_backend",
                jit_level="O0",
            )(ms_x)

        data = output.asnumpy()
        sample_mean = data.mean()
        assert np.allclose(sample_mean, prob, atol=0.03)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli_randomness(mode):
    """
    Feature: randomness behavior for bernoulli.
    Description: test that consecutive calls produce different results.
    Expectation: randomness behavior is correct.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (10, 10)
    dtype = np.float32
    x_np = np.full(shape, 0.5, dtype=dtype)

    ms_x1 = ms.Tensor(x_np)
    ms_x2 = ms.Tensor(x_np)

    if mode == "pynative":
        output1 = bernoulli_forward_func(ms_x1)
        output2 = bernoulli_forward_func(ms_x2)
    else:
        func = jit(
            bernoulli_forward_func,
            backend="ms_backend",
            jit_level="O0",
        )
        output1 = func(ms_x1)
        output2 = func(ms_x2)

    # With p=0.5, two independent samples should be different with high probability
    assert not np.array_equal(output1.asnumpy(), output2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli_non_contiguous(mode):
    """
    Feature: non-contiguous tensor support for bernoulli.
    Description: test bernoulli with non-contiguous input tensors.
    Expectation: output is correct for non-contiguous inputs.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Create non-contiguous tensor via transpose
    shape = (3, 4, 5)
    dtype = np.float32
    x_np = generate_random_prob(shape, dtype)
    ms_x = ms.Tensor(x_np).transpose(2, 0, 1)  # Non-contiguous

    if mode == "pynative":
        output = bernoulli_forward_func(ms_x)
    else:
        output = jit(
            bernoulli_forward_func,
            backend="ms_backend",
            jit_level="O0",
        )(ms_x)

    # Check output shape matches transposed shape
    assert output.shape == (5, 3, 4)
    # Check values are 0 or 1
    output_np = output.asnumpy()
    assert np.all((output_np == 0) | (output_np == 1))
