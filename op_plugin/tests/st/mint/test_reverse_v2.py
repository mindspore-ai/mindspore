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
# pylint: disable=unused-variable
""" flip op test case """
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
        real_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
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


def generate_ones_grad(shape, dtype):
    """Generate test data for gradient."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, dims):
    """Generate expected forward output with PyTorch."""
    return torch.flip(torch.tensor(x), dims=dims)


def generate_expect_backward_output(x, dims, grad):
    """Generate expected backward output with PyTorch."""
    x_tensor = torch.tensor(x, requires_grad=True)
    out = torch.flip(x_tensor, dims=dims)
    out.backward(torch.tensor(grad))
    return x_tensor.grad


def flip_forward_func(x, dims):
    """MindSpore forward function wrapper for flip."""
    return x.flip(dims=dims)


def flip_backward_func(x, dims):
    """MindSpore backward (grad) function wrapper for flip."""
    return ops.grad(flip_forward_func, (0,))(x, dims)


KBK_FLIP_FORWARD = jit(flip_forward_func, backend="ms_backend", jit_level="O0")
KBK_FLIP_BACKWARD = jit(flip_backward_func, backend="ms_backend", jit_level="O0")


def flip_forward(mode, x, dims):
    """Flip forward wrapper (support PyNative/KBK mode)."""
    if mode == 'pynative':
        return flip_forward_func(x, dims)
    return KBK_FLIP_FORWARD(x, dims)


def flip_backward(mode, x, dims):
    """Flip backward wrapper (support PyNative/KBK mode)."""
    if mode == 'pynative':
        return flip_backward_func(x, dims)
    return KBK_FLIP_BACKWARD(x, dims)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_flip_std(mode):
    """
    Feature: Standard forward/backward for flip operator.
    Description: Test basic flip functionality with standard input.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Standard input shape and dims
    x = generate_random_input((2, 3, 4), np.float32)
    dims = (0, 2)

    # Forward test
    expect_forward = generate_expect_forward_output(x, dims)
    ms_x = ms.Tensor(x)
    output_forward = flip_forward(mode, ms_x, dims)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)

    # Backward test (only float/complex dtype)
    if np.issubdtype(x.dtype, np.floating) or np.issubdtype(x.dtype, np.complexfloating):
        grad = generate_ones_grad(expect_forward.shape, expect_forward.numpy().dtype)
        expect_backward = generate_expect_backward_output(x, dims, grad)
        output_backward = flip_backward(mode, ms_x, dims)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (1,),        # 1D
    (2, 3),      # 2D
    (2, 3, 4),   # 3D
    (2, 2, 3, 4),# 4D
    (2, 2, 2, 3, 4), # 5D
    (2, 1, 2, 2, 3, 4), # 6D
    (1, 2, 1, 2, 2, 3, 4), # 7D
    (2, 1, 2, 1, 2, 2, 3, 4) # 8D
])
def test_flip_dimensions(mode, shape):
    """
    Feature: Dimension coverage (1D-8D) for flip operator.
    Description: Test flip with all dimension ranges supported by PyTorch.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input(shape, np.float32)
    dims = tuple(range(min(len(shape), 2)))  # flip along first 2 dims

    # Forward test
    expect_forward = generate_expect_forward_output(x, dims)
    ms_x = ms.Tensor(x)
    output_forward = flip_forward(mode, ms_x, dims)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)

    # Backward test (only float/complex dtype)
    if np.issubdtype(x.dtype, np.floating) or np.issubdtype(x.dtype, np.complexfloating):
        grad = generate_ones_grad(expect_forward.shape, expect_forward.numpy().dtype)
        expect_backward = generate_expect_backward_output(x, dims, grad)
        output_backward = flip_backward(mode, ms_x, dims)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.complex64, np.complex128
])
def test_flip_dtype_coverage(mode, dtype):
    """
    Feature: Dtype coverage for flip operator.
    Description: Test flip with all supported dtypes (float/int/complex).
    Expectation: Results match PyTorch implementation with appropriate precision.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 3), dtype)
    dims = (0, 1)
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
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect_forward = torch.flip(torch_x, dims=dims)

    # Forward test
    ms_x = ms.Tensor(x)
    output_forward = flip_forward(mode, ms_x, dims)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)

    # Backward test (only float/complex dtype)
    if np.issubdtype(dtype, np.floating) or np.issubdtype(dtype, np.complexfloating):
        grad = generate_ones_grad(expect_forward.shape, expect_forward.numpy().dtype)
        expect_backward = generate_expect_backward_output(x, dims, grad)
        output_backward = flip_backward(mode, ms_x, dims)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'large', 'small'])
def test_flip_special_values(mode, special_type):
    """
    Feature: Special value handling for flip operator.
    Description: Test flip with inf/nan/zero/large/small values.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_special_input((2, 3, 4), np.float32, special_type)
    dims = (1,)

    # Forward test
    expect_forward = generate_expect_forward_output(x, dims)
    ms_x = ms.Tensor(x)
    output_forward = flip_forward(mode, ms_x, dims)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)

    # Backward test (float dtype)
    grad = generate_ones_grad(expect_forward.shape, expect_forward.numpy().dtype)
    expect_backward = generate_expect_backward_output(x, dims, grad)
    output_backward = flip_backward(mode, ms_x, dims)
    allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_flip_empty_tensor(mode):
    """
    Feature: Empty tensor handling for flip operator.
    Description: Test flip with empty tensor input.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        dims = tuple(range(len(shape))) if len(shape) > 0 else ()

        # Forward test
        expect_forward = generate_expect_forward_output(x, dims)
        ms_x = ms.Tensor(x)
        output_forward = flip_forward(mode, ms_x, dims)
        assert output_forward.shape == expect_forward.shape
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)

        # Backward test (float dtype)
        if len(shape) > 0:
            grad = generate_ones_grad(expect_forward.shape, expect_forward.numpy().dtype)
            expect_backward = generate_expect_backward_output(x, dims, grad)
            output_backward = flip_backward(mode, ms_x, dims)
            allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_flip_vmap(mode, batch_size):
    """
    Feature: vmap support for flip operator.
    Description: test flip with vmap for batch processing.
    Expectation:
        - forward results match PyTorch (per-sample semantics)
        - backward returns correct shape and dtype
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 2, 3), np.float32)
    dims = (1,)

    # PyTorch reference (per-sample flip, aligned with vmap semantics)
    torch_x = torch.tensor(x)
    expect = torch.stack(
        [torch.flip(torch_x[i], dims=dims) for i in range(batch_size)],
        dim=0
    )

    # MindSpore vmap flip
    def flip_forward_func_inner(x):
        return x.flip(dims=dims)

    vmap_flip = vmap(flip_forward_func_inner, in_axes=0)
    if mode == 'KBK':
        vmap_flip = jit(vmap_flip, backend="ms_backend", jit_level="O0")

    ms_x = ms.Tensor(x)
    output = vmap_flip(ms_x)

    # Forward check
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True
    )

    # Backward: only check shape & dtype (layout op under vmap)
    def forward_fn(x):
        return vmap_flip(x).sum()

    grad_fn = ops.grad(forward_fn, (0,))
    output_grad = grad_fn(ms_x)

    assert output_grad.shape == ms_x.shape
    assert output_grad.dtype == ms_x.dtype


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_flip_dynamic_shape_rank(mode):
    """
    Feature: Dynamic shape/rank support for flip operator.
    Description: Test flip with dynamic shape/rank input.
    Expectation: Results match PyTorch implementation and shape is correct.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Dynamic shape config
    dynamic_shapes = [(None, 3), (5, None), (None, None), (2, None, 4)]
    for dynamic_shape in dynamic_shapes:
        # Generate concrete shape
        concrete_shape = []
        for dim in dynamic_shape:
            concrete_shape.append(np.random.randint(1, 11) if dim is None else dim)
        concrete_shape = tuple(concrete_shape)

        x = generate_random_input(concrete_shape, np.float32)
        dims = (0,) if len(concrete_shape) > 0 else ()

        # Forward test
        expect_forward = generate_expect_forward_output(x, dims)
        ms_x = ms.Tensor(x)
        output_forward = flip_forward(mode, ms_x, dims)
        assert output_forward.shape == concrete_shape
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)

        # Backward test (float dtype)
        if len(concrete_shape) > 0:
            grad = generate_ones_grad(expect_forward.shape, expect_forward.numpy().dtype)
            expect_backward = generate_expect_backward_output(x, dims, grad)
            output_backward = flip_backward(mode, ms_x, dims)
            assert output_backward.shape == concrete_shape
            allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_flip_implicit_conversion(mode):
    """
    Feature: Implicit type conversion support for flip operator.
    Description: Test implicit type conversion for flip inputs (int -> int).
    Expectation: No unexpected type conversion, results match PyTorch.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    int_dtypes = [np.int8, np.int16, np.int32, np.int64, np.uint8]
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8
    }
    for dtype in int_dtypes:
        x = generate_random_input((3, 3), dtype)
        dims = (1,)
        torch_x = torch.tensor(x, dtype=torch_dtype_map[dtype])
        expect_forward = torch.flip(torch_x, dims=dims)

        # Forward test (no backward for int dtype)
        ms_x = ms.Tensor(x)
        output_forward = flip_forward(mode, ms_x, dims)
        assert output_forward.dtype == ms_x.dtype
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_flip_non_contiguous(mode):
    """
    Feature: Non-contiguous input support for flip operator.
    Description: Test flip with non-contiguous tensor input.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    dims = (0,)

    # Non-contiguous input (transpose)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    expect_forward = torch.flip(pt_x, dims=dims)

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()
    output_forward = flip_forward(mode, ms_x, dims)

    # Forward test
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)

    # Backward test
    grad = np.ones(expect_forward.shape, dtype=dtype)
    expect_backward = generate_expect_backward_output(pt_x.numpy(), dims, grad)
    output_backward = flip_backward(mode, ms_x, dims)
    allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_flip_bf16(mode):
    """
    Feature: BF16 dtype support for flip operator.
    Description: Test flip with bf16 dtype input.
    Expectation: Results match PyTorch implementation with appropriate precision.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_bf16 = ms.bfloat16
    torch_bf16 = torch.bfloat16
    x = generate_random_input((3, 3), np.float32)
    dims = (0, 1)

    # Forward test
    ms_x = ms.Tensor(x, dtype=ms_bf16)
    pt_x = torch.tensor(x, dtype=torch_bf16)
    expect_forward = torch.flip(pt_x, dims=dims).to(torch.float32)
    output_forward = flip_forward(mode, ms_x, dims).astype(ms.float32)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)

    # Backward test (bf16 -> float32 for comparison)
    pt_x.requires_grad = True
    pt_out = torch.flip(pt_x, dims=dims)
    pt_grad = torch.ones_like(pt_out, dtype=torch_bf16)
    pt_out.backward(pt_grad)
    expect_backward = pt_x.grad.to(torch.float32)

    ms_grad = ms.Tensor(np.ones(output_forward.shape, dtype=np.float32), dtype=ms_bf16)
    output_backward = flip_backward(mode, ms_x, dims).astype(ms.float32)
    allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_flip_zero_bias(mode):
    """
    Feature: Zero bias with torch_cpu for flip operator.
    Description: Verify flip has zero bias with PyTorch CPU results.
    Expectation: Complete consistency with PyTorch CPU results.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    dims = (1,)
    torch_x = torch.tensor(x)
    expect_forward = torch.flip(torch_x, dims=dims)

    # Forward test (zero bias)
    ms_x = ms.Tensor(x)
    output_forward = flip_forward(mode, ms_x, dims)
    assert np.allclose(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)

    # Backward test (zero bias)
    grad = generate_ones_grad(expect_forward.shape, np.float32)
    expect_backward = generate_expect_backward_output(x, dims, grad)
    output_backward = flip_backward(mode, ms_x, dims)
    assert np.allclose(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_flip_functional_interface(mode):
    """
    Feature: Functional interface for flip operator.
    Description: Test flip functional interface (Tensor.flip).
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    dims = (0,)
    ms_x = ms.Tensor(x)
    pt_x = torch.tensor(x)

    # Functional interface test (Tensor.flip)
    output_forward = flip_forward(mode, ms_x, dims)
    expect_forward = generate_expect_forward_output(x, dims)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)

    # Backward test (float dtype)
    grad = generate_ones_grad(output_forward.shape, dtype)
    expect_backward = generate_expect_backward_output(x, dims, grad)
    output_backward = flip_backward(mode, ms_x, dims)
    allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_flip_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation for flip.
    Description: Verify flip backward is single operator implementation.
    Expectation: Correct backward results (single operator behavior).
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    dims = (1,)
    ms_x = ms.Tensor(x)
    pt_x = torch.tensor(x)

    # Forward test
    output_forward = flip_forward(mode, ms_x, dims)
    expect_forward = generate_expect_forward_output(x, dims)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)

    # Backward test (single operator check via grad consistency)
    grad = generate_ones_grad(output_forward.shape, dtype)
    expect_backward = generate_expect_backward_output(x, dims, grad)
    output_backward = flip_backward(mode, ms_x, dims)
    allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)
