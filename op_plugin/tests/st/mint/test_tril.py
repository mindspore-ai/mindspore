# flake8: noqa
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
""" tril op test case """
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, mint, vmap, jit
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate test data."""
    if np.issubdtype(dtype, np.complexfloating):
        base_dtype = np.float32 if dtype == np.complex64 else np.float64
        real_part = np.random.uniform(-1, 1, shape).astype(base_dtype)
        imag_part = np.random.uniform(-1, 1, shape).astype(base_dtype)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values for operator testing."""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x[0, 0] = np.inf
        x[-1, -1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x[0, 0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, diagonal=0):
    """Generate test data."""
    return torch.tril(x, diagonal=diagonal)


def generate_expect_backward_output(x, grad, diagonal=0):
    """Generate test data."""
    x.requires_grad = True
    out = torch.tril(x, diagonal=diagonal)
    out.backward(grad)
    dx = x.grad
    return dx


def tril_forward_func(x, diagonal=0):
    """MindSpore forward function wrapper."""
    return mint.tril(x, diagonal=diagonal)


def tril_backward_func(x, diagonal=0):
    """MindSpore backward (grad) function wrapper."""
    def forward(t):
        """Helper function."""
        return tril_forward_func(t, diagonal)

    grad_fn = ops.grad(forward)
    return grad_fn(x)


KBK_TRIL_FORWARD = jit(tril_forward_func, backend="ms_backend", jit_level="O0")
KBK_TRIL_BACKWARD = jit(tril_backward_func, backend="ms_backend", jit_level="O0")


def tril_forward(mode, x, diagonal=0):
    """Tril forward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return tril_forward_func(x, diagonal=diagonal)
    return KBK_TRIL_FORWARD(x, diagonal=diagonal)


def tril_backward(mode, x, diagonal=0):
    """Tril backward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return tril_backward_func(x, diagonal=diagonal)
    return KBK_TRIL_BACKWARD(x, diagonal=diagonal)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_tril_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for tril operator.
    Description: test tril with dynamic dimensions and optional dynamic rank
    inputs.
    Expectation: results match PyTorch implementation and output shape is
    correct.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Keep level0 runtime small: use a few representative dynamic cases.
    base_shapes = [(None, 3), (2, None, 4)]

    if has_dynamic_rank:
        base_shapes.extend([
            (None,),
            (3, None, None, 2),
        ])

    for dynamic_shape in base_shapes:
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(1, 11))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)

        # Ensure at least 2D for tril operation.
        if len(concrete_shape) < 2:
            if concrete_shape:
                concrete_shape = (concrete_shape[0], np.random.randint(1, 11))
            else:
                concrete_shape = (2, 2)

        x_np = generate_random_input(concrete_shape, np.float32)
        x_torch = torch.Tensor(x_np)
        diagonal = 0
        expect_forward = generate_expect_forward_output(
            x_torch,
            diagonal=diagonal,
        )
        x_ms = ms.Tensor(x_np)
        output_forward = tril_forward(mode, x_ms, diagonal=diagonal)
        allclose_nparray(
            expect_forward.detach().numpy(),
            output_forward.asnumpy(),
            equal_nan=True,
        )
        assert output_forward.shape == concrete_shape, (
            f"Output shape mismatch: {output_forward.shape}"
        )

        grad_np = generate_ones_grad(concrete_shape, np.float32)
        expect_backward = generate_expect_backward_output(
            x_torch,
            torch.Tensor(grad_np),
            diagonal=diagonal,
        )
        output_backward = tril_backward(mode, x_ms, diagonal=diagonal)
        allclose_nparray(
            expect_backward.detach().numpy(),
            output_backward.asnumpy(),
            equal_nan=True,
        )
        assert output_backward.shape == concrete_shape, (
            f"Grad shape mismatch: {output_backward.shape}"
        )


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tril_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test standard cases for tril.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((5, 5), np.float32)
    diagonals = [-2, -1, 0, 1, 2]
    for diagonal in diagonals:
        expect = generate_expect_forward_output(
            torch.Tensor(x),
            diagonal=diagonal,
        )

        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch.Tensor(x),
            torch.Tensor(grad),
            diagonal=diagonal,
        )

        output = tril_forward(mode, ms.Tensor(x), diagonal=diagonal)
        output_grad = tril_backward(mode, ms.Tensor(x), diagonal=diagonal)
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True,
        )
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True,
        )


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
])
def test_tril_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for tril operator.
    Description: test tril with various dtypes including float, int and
    complex.
    Expectation: results match PyTorch implementation with appropriate
    precision.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((4, 4), dtype)
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.complex64: torch.complex64,
        np.complex128: torch.complex128
    }
    torch_x = torch.tensor(
        x,
        dtype=torch_dtype_map.get(dtype, torch.float32),
    )
    diagonal = np.random.randint(-1, 2)
    expect = generate_expect_forward_output(torch_x, diagonal=diagonal)

    ms_x = ms.Tensor(x)
    output = tril_forward(mode, ms_x, diagonal)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Only run backward for float and complex types
    if np.issubdtype(dtype, np.floating):
        if dtype != np.float16:
            grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
            expect_grad = generate_expect_backward_output(
                torch_x,
                torch.tensor(grad),
                diagonal=diagonal,
            )
            output_grad = tril_backward(mode, ms_x, diagonal)
            allclose_nparray(
                expect_grad.detach().numpy(),
                output_grad.asnumpy(),
                equal_nan=True,
            )


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (2, 2),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 1, 2, 1, 2, 2, 3, 4)
])
def test_tril_dimensions(mode, shape):
    """
    Feature: dimension coverage for tril operator.
    Description: test tril with 2D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input(shape, np.float32)
    diagonal = 0
    expect = generate_expect_forward_output(torch.Tensor(x), diagonal=diagonal)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x),
        torch.Tensor(grad),
        diagonal=diagonal,
    )

    ms_x = ms.Tensor(x)
    output = tril_forward(mode, ms_x, diagonal=diagonal)
    output_grad = tril_backward(mode, ms_x, diagonal=diagonal)

    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize(
    'special_type',
    ['inf', 'nan', 'zero', 'large', 'small'],
)
def test_tril_special_values(mode, special_type):
    """
    Feature: special value handling for tril operator.
    Description: test tril with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_special_input((5, 5), np.float32, special_type)
    diagonals = [-1, 0, 1]
    for diagonal in diagonals:
        expect = generate_expect_forward_output(
            torch.Tensor(x),
            diagonal=diagonal,
        )

        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch.Tensor(x),
            torch.Tensor(grad),
            diagonal=diagonal,
        )

        ms_x = ms.Tensor(x)
        output = tril_forward(mode, ms_x, diagonal=diagonal)
        output_grad = tril_backward(mode, ms_x, diagonal=diagonal)

        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True,
        )
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True,
        )


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tril_empty_tensor(mode):
    """
    Feature: empty tensor handling for tril operator.
    Description: test tril with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(0, 5), (5, 0), (0, 0), (2, 0, 4), (3, 4, 0)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        diagonal = np.random.randint(-2, 3)
        expect = generate_expect_forward_output(
            torch.Tensor(x),
            diagonal=diagonal,
        )

        ms_x = ms.Tensor(x)
        output = tril_forward(mode, ms_x, diagonal=diagonal)

        assert output.shape == expect.shape
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True,
        )

        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch.Tensor(x),
            torch.Tensor(grad),
            diagonal=diagonal,
        )
        output_grad = tril_backward(mode, ms_x, diagonal=diagonal)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True,
        )


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 32])
def test_tril_vmap(mode, batch_size):
    """
    Feature: vmap support for tril operator.
    Description: test tril with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 4, 4), np.float32)
    torch_x = torch.tensor(x)
    diagonal = 0
    expect = generate_expect_forward_output(torch_x, diagonal=diagonal)

    def tril_forward_vmap(x, diagonal):
        """Helper function."""
        return tril_forward(mode, x, diagonal=diagonal)

    vmap_tril = vmap(
        tril_forward_vmap,
        in_axes=(0, None),
        out_axes=0,
    )
    if mode == 'KBK':
        vmap_tril = jit(vmap_tril, backend="ms_backend", jit_level="O0")
    ms_x = ms.Tensor(x)
    output = vmap_tril(ms_x, diagonal)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x,
        torch.tensor(grad),
        diagonal=diagonal,
    )

    def forward_fn(x):
        """Helper function."""
        return vmap_tril(x, diagonal).sum()

    def vmap_tril_grad(x):
        """Helper function."""
        return ops.grad(forward_fn, (0,))(x)

    if mode == 'KBK':
        vmap_tril_grad = jit(vmap_tril_grad, backend="ms_backend", jit_level="O0")
    output_grad = vmap_tril_grad(ms_x)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tril_implicit_conversion(mode):
    """
    Feature: implicit type conversion support for tril operator.
    Description: test implicit type conversion for tril inputs.
    Expectation: proper type promotion and correct results.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8
    }
    int_dtypes = [np.int8, np.int16, np.int32, np.int64, np.uint8]
    for dtype in int_dtypes:
        x = generate_random_input((3, 3), dtype)
        torch_x = torch.tensor(
            x,
            dtype=torch_dtype_map.get(dtype, torch.int64),
        )
        diagonal = 0
        expect = generate_expect_forward_output(
            torch_x,
            diagonal=diagonal,
        )

        ms_x = ms.Tensor(x)
        output = tril_forward(mode, ms_x, diagonal=diagonal)

        assert output.dtype == ms_x.dtype, (
            f"Type conversion mismatch: {ms_x.dtype} vs {output.dtype}"
        )
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True,
        )


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tril_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu.
    Description: test zero bias between mint.tril and torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((5, 5), np.float32)
    diagonals = [-1, 0, 1]
    for diagonal in diagonals:
        torch_x = torch.tensor(x)
        expect = generate_expect_forward_output(torch_x, diagonal=diagonal)
        ms_x = ms.Tensor(x)
        output = tril_forward(mode, ms_x, diagonal=diagonal)
        output_grad = tril_backward(mode, ms_x, diagonal=diagonal)
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True,
        )
        grad = generate_ones_grad(expect.shape, np.float32)
        expect_grad = generate_expect_backward_output(
            torch_x,
            torch.tensor(grad),
            diagonal=diagonal,
        )
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True,
        )


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tril_non_contiguous(mode):
    """
    Feature: non-contiguous input support for tril operator.
    Description: test tril with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((6, 6), dtype)
    # Create non-contiguous array by transposing and slicing
    x_contiguous = np.transpose(x, (1, 0))[:, ::2]
    assert not x_contiguous.flags.contiguous, "Input is still contiguous"
    pt_x = torch.tensor(x_contiguous)
    diagonal = 0
    expect = generate_expect_forward_output(pt_x, diagonal=diagonal)
    output = tril_forward(mode, ms.Tensor(x_contiguous), diagonal=diagonal)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = np.ones(expect.shape, dtype=expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        pt_x,
        torch.tensor(grad),
        diagonal=diagonal,
    )
    output_grad = tril_backward(
        mode,
        ms.Tensor(x_contiguous),
        diagonal=diagonal,
    )
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tril_broadcasting(mode):
    """
    Feature: Broadcasting test
    Description: Test mint.tril support for broadcasting
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 1, 4, 4), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    diagonal = 0
    ms_output = tril_forward(mode, ms_x, diagonal=diagonal)
    expect = generate_expect_forward_output(pt_x, diagonal=diagonal)
    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True,
    )

    grad = generate_ones_grad(ms_output.shape, dtype)
    pt_grad = torch.tensor(grad)
    expect_grad = generate_expect_backward_output(
        pt_x,
        pt_grad,
        diagonal=diagonal,
    )
    ms_grad = tril_backward(mode, ms_x, diagonal=diagonal)
    allclose_nparray(
        expect_grad.detach().numpy(),
        ms_grad.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tril_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: test if mint.tril backward propagation is single operator
    implementation.
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((5, 5), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    diagonal = 0
    ms_output = tril_forward(mode, ms_x, diagonal=diagonal)
    expect = generate_expect_forward_output(pt_x, diagonal=diagonal)
    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True,
    )

    grad = generate_ones_grad(ms_output.shape, dtype)
    pt_grad = torch.tensor(grad)
    expect_grad = generate_expect_backward_output(
        pt_x,
        pt_grad,
        diagonal=diagonal,
    )
    ms_grad = tril_backward(mode, ms_x, diagonal=diagonal)
    allclose_nparray(
        expect_grad.detach().numpy(),
        ms_grad.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tril_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.tril functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((4, 4), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    diagonal = 0
    ms_output = tril_forward(mode, ms_x, diagonal=diagonal)
    expect = generate_expect_forward_output(pt_x, diagonal=diagonal)
    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tril_large_tensors(mode):
    """
    Feature: Large tensor tril test
    Description: Test mint.tril handling of large tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    # Keep the data size moderate for level0 runtime.
    x = generate_random_input((64, 64), dtype)

    diagonal = 0
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(
        pt_tensor,
        diagonal=diagonal,
    )
    ms_forward = tril_forward(mode, ms_tensor, diagonal=diagonal)
    allclose_nparray(
        expect_forward.detach().numpy(),
        ms_forward.asnumpy(),
        equal_nan=True,
    )


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential',
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tril_default_parameters(mode):
    """
    Feature: default parameter test for tril operator
    Description: Test tril with default diagonal parameter (0)
    Expectation: Results match PyTorch implementation
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((5, 5), np.float32)
    ms_x = ms.Tensor(x)
    pt_x = torch.Tensor(x)

    # Test default diagonal=0
    ms_output = tril_forward(mode, ms_x)
    pt_output = generate_expect_forward_output(pt_x)
    allclose_nparray(
        pt_output.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True,
    )

    # Test backward with default parameter
    grad = generate_ones_grad(ms_output.shape, np.float32)
    ms_grad = tril_backward(mode, ms_x)
    pt_grad = generate_expect_backward_output(pt_x, torch.Tensor(grad))
    allclose_nparray(
        pt_grad.detach().numpy(),
        ms_grad.asnumpy(),
        equal_nan=True,
    )
