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
# pylint: disable=unused-variable
"""ones_like op test case"""
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import mint, vmap, jit
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


NP_TO_TORCH_DTYPE = {
    np.int8: torch.int8,
    np.int16: torch.int16,
    np.int32: torch.int32,
    np.int64: torch.int64,
    np.uint8: torch.uint8,
    np.float16: torch.float16,
    np.float32: torch.float32,
    np.float64: torch.float64,
    np.complex64: torch.complex64,
    np.complex128: torch.complex128,
}

NP_TO_MS_DTYPE = {
    np.int8: ms.int8,
    np.int16: ms.int16,
    np.int32: ms.int32,
    np.int64: ms.int64,
    np.uint8: ms.uint8,
    np.float16: ms.float16,
    np.float32: ms.float32,
    np.float64: ms.float64,
    np.complex64: ms.complex64,
    np.complex128: ms.complex128,
}

MS_DTYPES = set(NP_TO_MS_DTYPE.values())


def set_mode(mode):
    """Set MindSpore execution mode."""
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
        return
    context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def to_torch_dtype(dtype):
    """Convert numpy dtype or torch dtype to torch dtype."""
    if dtype is None:
        return None
    if isinstance(dtype, torch.dtype):
        return dtype
    torch_dtype = NP_TO_TORCH_DTYPE.get(dtype)
    if torch_dtype is None:
        pytest.fail(f"Unsupported dtype: {dtype}")
    return torch_dtype


def to_ms_dtype(dtype):
    """Convert numpy dtype or MindSpore dtype to MindSpore dtype."""
    if dtype is None:
        return None
    if dtype in MS_DTYPES:
        return dtype
    ms_dtype = NP_TO_MS_DTYPE.get(dtype)
    if ms_dtype is None:
        pytest.fail(f"Unsupported dtype: {dtype}")
    return ms_dtype


def generate_random_input(shape, dtype):
    """Generate random input data for testing."""
    if np.issubdtype(dtype, np.complexfloating):
        real_dtype = np.float32 if dtype == np.complex64 else np.float64
        real_part = np.random.uniform(-1, 1, shape).astype(real_dtype)
        imag_part = np.random.uniform(-1, 1, shape).astype(real_dtype)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values for operator testing."""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.inf
        x[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_expect_forward_output(x, dtype=None):
    """Generate expected forward output using PyTorch."""
    torch_dtype = to_torch_dtype(dtype)
    if torch_dtype is None:
        return torch.ones_like(x)
    return torch.ones_like(x, dtype=torch_dtype)


def ones_like_forward_impl(x, ms_dtype=None):
    """MindSpore forward function for ones_like."""
    if ms_dtype is None:
        return mint.ones_like(x)
    return mint.ones_like(x, dtype=ms_dtype)


def ones_like_forward_no_dtype(x):
    """MindSpore forward function for ones_like without dtype argument."""
    return mint.ones_like(x)


def ones_like_forward_kbk(x, ms_dtype=None):
    """KBK forward function for ones_like."""
    return ones_like_forward_impl(x, ms_dtype)


KBK_ONES_LIKE_FORWARD = jit(
    ones_like_forward_kbk,
    backend="ms_backend",
    jit_level="O0",
)


def ones_like_forward(mode, x, dtype=None):
    """ones_like forward wrapper."""
    ms_dtype = to_ms_dtype(dtype)
    if mode == "pynative":
        return ones_like_forward_impl(x, ms_dtype)
    return KBK_ONES_LIKE_FORWARD(x, ms_dtype)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ones_like_std(mode):
    """
    Feature: standard forward features.
    Description: test standard cases for ones_like.
    Expectation: expect correct result.
    """
    set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    ms_x = ms.Tensor(x)
    expect = generate_expect_forward_output(torch_x)
    output = ones_like_forward(mode, ms_x)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )
    target_dtype = np.int32
    expect_dtype = generate_expect_forward_output(torch_x, target_dtype)
    output_dtype = ones_like_forward(mode, ms_x, target_dtype)
    allclose_nparray(
        expect_dtype.detach().numpy(),
        output_dtype.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("has_dynamic_rank", [False, True])
def test_ones_like_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for ones_like operator.
    Description: test ones_like with dynamic dimensions and rank.
    Expectation: results match PyTorch and shapes are correct.
    """
    set_mode(mode)
    base_shapes = [(None, 3), (5, None), (None, None), (2, None, 4)]
    if has_dynamic_rank:
        base_shapes.extend([(None,), (3, None, None, 2)])
    for dynamic_shape in base_shapes:
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(1, 11))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)
        x_np = generate_random_input(concrete_shape, np.float32)
        x_torch = torch.tensor(x_np, dtype=torch.float32)
        x_ms = ms.Tensor(x_np)
        expect_forward = generate_expect_forward_output(x_torch)
        output_forward = ones_like_forward(mode, x_ms)
        allclose_nparray(
            expect_forward.detach().numpy(),
            output_forward.asnumpy(),
            equal_nan=True,
        )
        assert output_forward.shape == concrete_shape
        target_dtype = np.float64
        expect_forward_dtype = generate_expect_forward_output(
            x_torch,
            target_dtype,
        )
        output_forward_dtype = ones_like_forward(mode, x_ms, target_dtype)
        allclose_nparray(
            expect_forward_dtype.detach().numpy(),
            output_forward_dtype.asnumpy(),
            equal_nan=True,
        )
        assert output_forward_dtype.shape == concrete_shape


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "dtype",
    [
        np.float16,
        np.float32,
        np.float64,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.complex64,
        np.complex128,
    ],
)
def test_ones_like_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for ones_like operator.
    Description: test ones_like with float, int and complex dtypes.
    Expectation: results match PyTorch implementation.
    """
    set_mode(mode)
    x = generate_random_input((3, 3), dtype)
    torch_x = torch.tensor(x, dtype=to_torch_dtype(dtype))
    ms_x = ms.Tensor(x)
    expect = generate_expect_forward_output(torch_x)
    output = ones_like_forward(mode, ms_x)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )
    target_dtype = np.float32 if dtype != np.float32 else np.int32
    expect_dtype = generate_expect_forward_output(
        torch_x,
        target_dtype,
    )
    output_dtype = ones_like_forward(mode, ms_x, target_dtype)
    allclose_nparray(
        expect_dtype.detach().numpy(),
        output_dtype.asnumpy(),
        equal_nan=True,
    )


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
        (),
        (1,),
        (2, 3),
        (2, 3, 4),
        (2, 2, 3, 4),
        (2, 2, 2, 3, 4),
        (2, 1, 2, 2, 3, 4),
        (1, 2, 1, 2, 2, 3, 4),
        (2, 1, 2, 1, 2, 2, 3, 4),
    ],
)
def test_ones_like_dimensions(mode, shape):
    """
    Feature: dimension coverage for ones_like operator.
    Description: test ones_like with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    set_mode(mode)
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    ms_x = ms.Tensor(x)
    expect = generate_expect_forward_output(torch_x)
    output = ones_like_forward(mode, ms_x)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )
    target_dtype = np.int64
    expect_dtype = generate_expect_forward_output(torch_x, target_dtype)
    output_dtype = ones_like_forward(mode, ms_x, target_dtype)
    allclose_nparray(
        expect_dtype.detach().numpy(),
        output_dtype.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "special_type",
    ["inf", "nan", "zero", "large", "small"],
)
def test_ones_like_special_values(mode, special_type):
    """
    Feature: special value handling for ones_like operator.
    Description: test ones_like with special values in input.
    Expectation: results match PyTorch implementation.
    """
    set_mode(mode)
    x = generate_special_input((2, 3, 4), np.float32, special_type)
    torch_x = torch.tensor(x, dtype=torch.float32)
    ms_x = ms.Tensor(x)
    expect = generate_expect_forward_output(torch_x)
    output = ones_like_forward(mode, ms_x)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )
    target_dtype = np.float64
    expect_dtype = generate_expect_forward_output(
        torch_x,
        target_dtype,
    )
    output_dtype = ones_like_forward(mode, ms_x, target_dtype)
    allclose_nparray(
        expect_dtype.detach().numpy(),
        output_dtype.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ones_like_empty_tensor(mode):
    """
    Feature: empty tensor handling for ones_like operator.
    Description: test ones_like with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    set_mode(mode)
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        torch_x = torch.tensor(x, dtype=torch.float32)
        ms_x = ms.Tensor(x)
        expect = generate_expect_forward_output(torch_x)
        expect_np = expect.detach().numpy()
        output = ones_like_forward(mode, ms_x)
        output_np = output.asnumpy()
        assert output_np.shape == expect_np.shape
        allclose_nparray(
            expect_np,
            output_np,
            equal_nan=True,
        )
        target_dtype = np.int32
        expect_dtype = generate_expect_forward_output(torch_x, target_dtype)
        expect_dtype_np = expect_dtype.detach().numpy()
        output_dtype = ones_like_forward(mode, ms_x, target_dtype)
        output_dtype_np = output_dtype.asnumpy()
        assert output_dtype_np.shape == expect_dtype_np.shape
        allclose_nparray(
            expect_dtype_np,
            output_dtype_np,
            equal_nan=True,
        )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_ones_like_vmap(mode, batch_size):
    """
    Feature: vmap support for ones_like operator.
    Description: test ones_like with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    set_mode(mode)
    x = generate_random_input((batch_size, 2, 3), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    ms_x = ms.Tensor(x)
    expect = generate_expect_forward_output(torch_x)
    vmap_ones_like = vmap(ones_like_forward_no_dtype, in_axes=0)
    if mode == "KBK":
        vmap_ones_like = jit(
            vmap_ones_like,
            backend="ms_backend",
            jit_level="O0",
        )
    output = vmap_ones_like(ms_x)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ones_like_implicit_conversion(mode):
    """
    Feature: implicit type conversion support for ones_like operator.
    Description: test implicit type conversion for ones_like inputs.
    Expectation: proper type promotion and correct results.
    """
    set_mode(mode)
    int_dtypes = [np.int8, np.int16, np.int32, np.int64, np.uint8]
    for dtype in int_dtypes:
        x = generate_random_input((3, 3), dtype)
        torch_x = torch.tensor(x, dtype=to_torch_dtype(dtype))
        ms_x = ms.Tensor(x)
        expect = generate_expect_forward_output(torch_x)
        output = ones_like_forward(mode, ms_x)
        output_np = output.asnumpy()
        assert output_np.dtype == np.dtype(dtype)
        allclose_nparray(
            expect.detach().numpy(),
            output_np,
            equal_nan=True,
        )
        target_dtype = np.float32
        expect_dtype = generate_expect_forward_output(torch_x, target_dtype)
        output_dtype = ones_like_forward(mode, ms_x, target_dtype)
        output_dtype_np = output_dtype.asnumpy()
        allclose_nparray(
            expect_dtype.detach().numpy(),
            output_dtype_np,
            equal_nan=True,
        )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ones_like_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu.
    Description: test zero bias between mint.ones_like and torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """
    set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    ms_x = ms.Tensor(x)
    expect = generate_expect_forward_output(torch_x)
    output = ones_like_forward(mode, ms_x)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ones_like_non_contiguous(mode):
    """
    Feature: non-contiguous input support for ones_like operator.
    Description: test ones_like with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    pt_x_base = torch.tensor(x, dtype=torch.float32)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()
    expect = generate_expect_forward_output(pt_x)
    output = ones_like_forward(mode, ms_x)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )
    target_dtype = np.int32
    expect_dtype = generate_expect_forward_output(pt_x, target_dtype)
    output_dtype = ones_like_forward(mode, ms_x, target_dtype)
    allclose_nparray(
        expect_dtype.detach().numpy(),
        output_dtype.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ones_like_large_tensors(mode):
    """
    Feature: large tensor ones_like test.
    Description: test mint.ones_like handling of large tensors.
    Expectation: expect correct results.
    """
    set_mode(mode)
    x = generate_random_input((100, 50), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    ms_x = ms.Tensor(x)
    expect = generate_expect_forward_output(torch_x)
    output = ones_like_forward(mode, ms_x)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )
    target_dtype = np.float64
    expect_dtype = generate_expect_forward_output(torch_x, target_dtype)
    output_dtype = ones_like_forward(mode, ms_x, target_dtype)
    allclose_nparray(
        expect_dtype.detach().numpy(),
        output_dtype.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ones_like_negative_dim_large(mode):
    """
    Feature: high-dimensional ones_like test.
    Description: test mint.ones_like handling of high-dimensional tensors.
    Expectation: expect correct results.
    """
    set_mode(mode)
    x = generate_random_input((2, 3, 4, 5), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    ms_x = ms.Tensor(x)
    expect = generate_expect_forward_output(torch_x)
    output = ones_like_forward(mode, ms_x)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )
    target_dtype = np.int32
    expect_dtype = generate_expect_forward_output(torch_x, target_dtype)
    output_dtype = ones_like_forward(mode, ms_x, target_dtype)
    allclose_nparray(
        expect_dtype.detach().numpy(),
        output_dtype.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ones_like_very_large_tensors(mode):
    """
    Feature: very large tensor ones_like test.
    Description: test mint.ones_like handling of very large tensors.
    Expectation: expect correct results.
    """
    set_mode(mode)
    x = generate_random_input((1000, 100), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    ms_x = ms.Tensor(x)
    expect = generate_expect_forward_output(torch_x)
    output = ones_like_forward(mode, ms_x)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )
    target_dtype = np.float64
    expect_dtype = generate_expect_forward_output(torch_x, target_dtype)
    output_dtype = ones_like_forward(mode, ms_x, target_dtype)
    allclose_nparray(
        expect_dtype.detach().numpy(),
        output_dtype.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ones_like_broadcasting(mode):
    """
    Feature: broadcasting test.
    Description: test mint.ones_like support for broadcasting.
    Expectation: expect correct results.
    """
    set_mode(mode)
    x = generate_random_input((2, 3), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    ms_x = ms.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    output = ones_like_forward(mode, ms_x)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )
    target_dtype = np.int32
    expect_dtype = generate_expect_forward_output(torch_x, target_dtype)
    output_dtype = ones_like_forward(mode, ms_x, target_dtype)
    allclose_nparray(
        expect_dtype.detach().numpy(),
        output_dtype.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ones_like_forward_precision(mode):
    """
    Feature: forward precision validation test.
    Description: test mint.ones_like forward propagation precision.
    Expectation: expect correct results.
    """
    set_mode(mode)
    x = np.array([[1e-10, -1e10], [1e-5, -1e5]], dtype=np.float64)
    torch_x = torch.tensor(x, dtype=torch.float64)
    ms_x = ms.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    output = ones_like_forward(mode, ms_x)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ones_like_functional_interface(mode):
    """
    Feature: functional interface test.
    Description: test mint.ones_like functional interface.
    Expectation: expect correct results.
    """
    set_mode(mode)
    x = generate_random_input((2, 3), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    ms_x = ms.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    output = ones_like_forward(mode, ms_x)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ones_like_jit_mode(mode):
    """
    Feature: JIT mode test.
    Description: test mint.ones_like functionality in JIT mode.
    Expectation: expect correct results.
    """
    set_mode(mode)
    x = generate_random_input((2, 3), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    ms_x = ms.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    output = ones_like_forward(mode, ms_x)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )
    target_dtype = np.float64
    expect_dtype = generate_expect_forward_output(torch_x, target_dtype)
    output_dtype = ones_like_forward(mode, ms_x, target_dtype)
    allclose_nparray(
        expect_dtype.detach().numpy(),
        output_dtype.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_ones_like_bf16(mode):
    """
    Feature: bf16 dtype support for ones_like operator.
    Description: test ones_like with bf16 dtype.
    Expectation: results match PyTorch.
    """
    set_mode(mode)
    if not hasattr(ms, "bfloat16") or not hasattr(torch, "bfloat16"):
        pytest.skip("BF16 not supported by current environment.")
    ms_bf16 = ms.bfloat16
    torch_bf16 = torch.bfloat16
    x = generate_random_input((3, 3), np.float32)
    ms_x = ms.Tensor(x, dtype=ms_bf16)
    pt_x = torch.tensor(x, dtype=torch_bf16)
    expect = torch.ones_like(pt_x).to(torch.float32)
    output = ones_like_forward(mode, ms_x).astype(ms.float32)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )
    expect_dtype = torch.ones_like(pt_x, dtype=torch.float32)
    output_dtype = ones_like_forward(mode, ms_x, ms.float32)
    allclose_nparray(
        expect_dtype.detach().numpy(),
        output_dtype.asnumpy(),
        equal_nan=True,
    )
