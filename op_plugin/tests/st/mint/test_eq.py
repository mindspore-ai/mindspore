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
"""eq op test case"""
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import mint, vmap, jit, context
from tests.utils.mark_utils import arg_mark


# Set fixed random seed for reproducibility
np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate random input data."""
    if dtype == np.bool_:
        return (np.random.rand(*shape) > 0.5).astype(np.bool_)

    if np.issubdtype(dtype, np.complexfloating):
        base_dtype = np.float32 if dtype == np.complex64 else np.float64
        real_part = np.random.uniform(-1, 1, shape).astype(base_dtype)
        imag_part = np.random.uniform(-1, 1, shape).astype(base_dtype)
        return real_part + 1j * imag_part

    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)

    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate special input data for float types."""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x.flat[0] = np.inf
        x.flat[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x.flat[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_expect_forward_output(x, other):
    """Generate expected forward calculation results using PyTorch."""
    return torch.eq(x, other)


def eq_forward_func(x, other):
    """MindSpore forward calculation function."""
    return mint.eq(x, other)


KBK_EQ_FORWARD = jit(eq_forward_func, backend="ms_backend", jit_level="O0")


def eq_forward(mode, x, other):
    """Eq forward wrapper."""
    if mode == "pynative":
        return eq_forward_func(x, other)
    return KBK_EQ_FORWARD(x, other)


def assert_bool_array_equal(expected, actual):
    """Assert two boolean numpy arrays are equal."""
    assert expected.dtype == actual.dtype, (
        f"Dtype mismatch: expected {expected.dtype}, got {actual.dtype}"
    )
    assert expected.shape == actual.shape, (
        f"Shape mismatch: expected {expected.shape}, got {actual.shape}"
    )
    np.testing.assert_array_equal(expected, actual)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_eq_std(mode):
    """
    Feature: standard forward features.
    Description: test standard cases for eq.
    Expectation: expect correct result.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input((2, 3, 4), np.float32)
    other_np = generate_random_input((2, 3, 4), np.float32)

    expect = generate_expect_forward_output(
        torch.tensor(x_np), torch.tensor(other_np)
    ).numpy().astype(np.bool_)
    output = eq_forward(mode, ms.Tensor(x_np), ms.Tensor(other_np)).asnumpy()

    assert_bool_array_equal(expect, output)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "dtype",
    [np.float16, np.float32, np.float64, np.int32, np.int64, np.bool_],
)
def test_eq_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for eq operator.
    Description: test eq with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input((3, 4), dtype)
    other_np = generate_random_input((3, 4), dtype)

    expect = generate_expect_forward_output(
        torch.tensor(x_np), torch.tensor(other_np)
    ).numpy().astype(np.bool_)
    output = eq_forward(mode, ms.Tensor(x_np), ms.Tensor(other_np)).asnumpy()

    assert_bool_array_equal(expect, output)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_eq_complex_dtype(mode, dtype):
    """
    Feature: complex dtype support for eq operator.
    Description: test eq with complex dtypes.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input((2, 3), dtype)
    other_np = generate_random_input((2, 3), dtype)

    expect = generate_expect_forward_output(
        torch.tensor(x_np), torch.tensor(other_np)
    ).numpy().astype(np.bool_)
    output = eq_forward(mode, ms.Tensor(x_np), ms.Tensor(other_np)).asnumpy()

    assert_bool_array_equal(expect, output)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_eq_broadcasting(mode):
    """
    Feature: broadcasting test.
    Description: test mint.eq supports broadcasting.
    Expectation: expect correct results.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input((2, 3, 1), np.float32)
    other_np = generate_random_input((1, 3, 4), np.float32)

    expect = generate_expect_forward_output(
        torch.tensor(x_np), torch.tensor(other_np)
    ).numpy().astype(np.bool_)
    output = eq_forward(mode, ms.Tensor(x_np), ms.Tensor(other_np)).asnumpy()

    assert_bool_array_equal(expect, output)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_eq_nan_behavior(mode):
    """
    Feature: NaN behavior test.
    Description: test mint.eq behavior when NaN is present.
    Expectation: NaN compares to any value (including itself) returns False, aligned with PyTorch.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = np.array([np.nan, 1.0, np.nan, 2.0], dtype=np.float32)
    other_np = np.array([np.nan, 1.0, 0.0, np.nan], dtype=np.float32)

    expect = generate_expect_forward_output(
        torch.tensor(x_np), torch.tensor(other_np)
    ).numpy().astype(np.bool_)
    output = eq_forward(mode, ms.Tensor(x_np), ms.Tensor(other_np)).asnumpy()

    assert_bool_array_equal(expect, output)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_eq_vmap(mode, batch_size):
    """
    Feature: vmap support for eq operator.
    Description: test eq with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input((batch_size, 2, 3), np.float32)
    other_np = generate_random_input((batch_size, 2, 3), np.float32)

    vmap_eq = vmap(eq_forward_func, in_axes=(0, 0))
    if mode == "KBK":
        vmap_eq = jit(vmap_eq, backend="ms_backend", jit_level="O0")

    expect = generate_expect_forward_output(
        torch.tensor(x_np), torch.tensor(other_np)
    ).numpy().astype(np.bool_)
    output = vmap_eq(ms.Tensor(x_np), ms.Tensor(other_np)).asnumpy()

    assert_bool_array_equal(expect, output)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("has_dynamic_rank", [False, True])
def test_eq_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for eq operator.
    Description: test eq with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    base_shapes = [(None, 3), (5, None), (None, None), (2, None, 4)]
    if has_dynamic_rank:
        base_shapes.extend([(None,), (3, None, None, 2)])

    for dynamic_shape in base_shapes:
        concrete_shape = []
        for dim in dynamic_shape:
            concrete_shape.append(np.random.randint(1, 11) if dim is None else dim)
        concrete_shape = tuple(concrete_shape)

        x_np = generate_random_input(concrete_shape, np.float32)
        other_np = generate_random_input(concrete_shape, np.float32)

        expect = generate_expect_forward_output(
            torch.tensor(x_np), torch.tensor(other_np)
        ).numpy().astype(np.bool_)
        output = eq_forward(mode, ms.Tensor(x_np), ms.Tensor(other_np)).asnumpy()

        assert_bool_array_equal(expect, output)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize(
    "shape",
    [
        (),
        (1,),
        (2, 3),
        (2, 3, 4),
        (2, 2, 3, 4),
        (2, 2, 2, 3, 4),
        (2, 1, 2, 2, 3, 4),
        (2, 1, 2, 1, 2, 2, 3, 4),
    ],
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_eq_dimensions(mode, shape):
    """
    Feature: dimension coverage for eq operator.
    Description: test eq with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input(shape, np.float32)
    other_np = generate_random_input(shape, np.float32)

    expect = generate_expect_forward_output(
        torch.tensor(x_np), torch.tensor(other_np)
    ).numpy().astype(np.bool_)
    output = eq_forward(mode, ms.Tensor(x_np), ms.Tensor(other_np)).asnumpy()
    assert_bool_array_equal(expect, output)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["inf", "nan", "zero", "large", "small"])
def test_eq_special_values(mode, special_type):
    """
    Feature: special value handling for eq operator.
    Description: test eq with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_special_input((2, 3, 4), np.float32, special_type)
    other_np = generate_special_input((2, 3, 4), np.float32, special_type)

    expect = generate_expect_forward_output(
        torch.tensor(x_np), torch.tensor(other_np)
    ).numpy().astype(np.bool_)
    output = eq_forward(mode, ms.Tensor(x_np), ms.Tensor(other_np)).asnumpy()
    assert_bool_array_equal(expect, output)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_eq_empty_tensor(mode):
    """
    Feature: empty tensor handling for eq operator.
    Description: test eq with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x_np = generate_random_input(shape, np.float32)
        other_np = generate_random_input(shape, np.float32)

        expect = generate_expect_forward_output(
            torch.tensor(x_np), torch.tensor(other_np)
        ).numpy().astype(np.bool_)
        output = eq_forward(mode, ms.Tensor(x_np), ms.Tensor(other_np)).asnumpy()
        assert_bool_array_equal(expect, output)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_eq_non_contiguous(mode):
    """
    Feature: non-contiguous input support for eq operator.
    Description: test eq with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input((2, 3, 4), np.float32)
    other_np = generate_random_input((2, 3, 4), np.float32)

    pt_x_base = torch.tensor(x_np)
    pt_other_base = torch.tensor(other_np)
    pt_x = pt_x_base.transpose(0, 1)
    pt_other = pt_other_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    assert not pt_other.is_contiguous()

    ms_x_base = ms.Tensor(x_np)
    ms_other_base = ms.Tensor(other_np)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    ms_other = mint.transpose(ms_other_base, 0, 1)
    assert not ms_x.is_contiguous()
    assert not ms_other.is_contiguous()

    expect = generate_expect_forward_output(pt_x, pt_other).numpy().astype(np.bool_)
    output = eq_forward(mode, ms_x, ms_other).asnumpy()
    assert_bool_array_equal(expect, output)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_eq_scalar_other(mode):
    """
    Feature: scalar other support for eq operator.
    Description: test eq with tensor and python scalar.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input((2, 3, 4), np.float32)
    other = 0.0
    expect = generate_expect_forward_output(torch.tensor(x_np), other).numpy().astype(np.bool_)
    output = eq_forward(mode, ms.Tensor(x_np), other).asnumpy()
    assert_bool_array_equal(expect, output)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_eq_mixed_dtype(mode):
    """
    Feature: mixed dtype support for eq operator.
    Description: test eq with different input dtypes.
    Expectation: align with PyTorch if supported, otherwise skip.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input((2, 3), np.int32)
    other_np = generate_random_input((2, 3), np.float32)

    ms_x = ms.Tensor(x_np)
    ms_other = ms.Tensor(other_np)
    output = eq_forward(mode, ms_x, ms_other).asnumpy()

    expect = generate_expect_forward_output(
        torch.tensor(x_np), torch.tensor(other_np)
    ).numpy().astype(np.bool_)
    assert_bool_array_equal(expect, output)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_eq_large_tensors(mode):
    """
    Feature: large tensor eq test.
    Description: test mint.eq handling of large tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input((100, 50), np.float32)
    other_np = generate_random_input((100, 50), np.float32)

    expect = generate_expect_forward_output(
        torch.tensor(x_np), torch.tensor(other_np)
    ).numpy().astype(np.bool_)
    output = eq_forward(mode, ms.Tensor(x_np), ms.Tensor(other_np)).asnumpy()
    assert_bool_array_equal(expect, output)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_eq_functional_interface(mode):
    """
    Feature: functional interface test.
    Description: test mint.eq functional interface.
    Expectation: expect correct results.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input((2, 3, 4), np.float32)
    other_np = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(
        torch.tensor(x_np), torch.tensor(other_np)
    ).numpy().astype(np.bool_)
    output = mint.eq(ms.Tensor(x_np), ms.Tensor(other_np)).asnumpy()
    assert_bool_array_equal(expect, output)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_eq_jit_mode(mode):
    """
    Feature: JIT mode test.
    Description: test mint.eq functionality in JIT mode.
    Expectation: expect correct results.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input((2, 3), np.float32)
    other_np = generate_random_input((2, 3), np.float32)

    jit_eq = jit(eq_forward_func, backend="ms_backend", jit_level="O0")
    expect = generate_expect_forward_output(
        torch.tensor(x_np), torch.tensor(other_np)
    ).numpy().astype(np.bool_)
    output = jit_eq(ms.Tensor(x_np), ms.Tensor(other_np)).asnumpy()
    assert_bool_array_equal(expect, output)
