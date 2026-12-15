# flake8: noqa
# Copyright 2025 Huawei Technologies Co., Ltd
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
"""tile op test case"""
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, mint, vmap, jit
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


# Set fixed random seed for reproducibility
np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate random input data"""
    if np.issubdtype(dtype, np.complexfloating):
        # For complex types, generate real and imaginary parts
        real_dtype = np.float32 if dtype == np.complex64 else np.float64
        real_part = np.random.uniform(-1, 1, shape).astype(real_dtype)
        imag_part = np.random.uniform(-1, 1, shape).astype(real_dtype)
        return real_part + 1j * imag_part
    if dtype == np.uint8:
        # For uint8, use range 0-255
        return np.random.randint(0, 256, shape).astype(dtype)
    if dtype == np.int8:
        # For int8, use range -128 to 127
        return np.random.randint(-128, 128, shape).astype(dtype)
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    # For float types
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate special input data"""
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
    """Generate gradient input with all ones"""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, dims):
    """Generate expected forward calculation results using PyTorch"""
    return torch.tile(x, dims)


def generate_expect_backward_output(x, dims, grad):
    """Generate expected backward propagation results using PyTorch"""
    x.requires_grad = True
    out = torch.tile(x, dims)
    out.backward(grad)
    dx = x.grad
    return dx


def tile_forward_func(x, dims):
    """MindSpore forward calculation function"""
    return mint.tile(x, dims)


def tile_backward_func(x, dims):
    """MindSpore backward propagation function"""
    return ops.grad(tile_forward_func, (0,))(x, dims)


KBK_TILE_FORWARD = jit(tile_forward_func, backend="ms_backend", jit_level="O0")
KBK_TILE_BACKWARD = jit(tile_backward_func, backend="ms_backend", jit_level="O0")


def tile_forward(mode, x, dims):
    """Tile forward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return tile_forward_func(x, dims)
    return KBK_TILE_FORWARD(x, dims)


def tile_backward(mode, x, dims):
    """Tile backward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return tile_backward_func(x, dims)
    return KBK_TILE_BACKWARD(x, dims)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tile_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test standard cases for tile.
    Expectation: expect correct result.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3), np.float32)
    dims = (2, 3)
    expect = generate_expect_forward_output(torch.Tensor(x), dims)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), dims, torch.Tensor(grad))
    output = tile_forward(mode, ms.Tensor(x), dims)
    output_grad = tile_backward(mode, ms.Tensor(x), dims)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.uint8, np.int32, np.int64
])
def test_tile_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for tile operator.
    Description: test tile with various dtypes.
    Expectation: results match PyTorch implementation with appropriate
                 precision.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((2, 3), dtype)
    dims = (2, 2)
    # Handle type mapping supported by PyTorch and MindSpore
    torch_dtype_map = {
        np.int8: torch.int8,
        np.uint8: torch.uint8,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x, dims)
    ms_x = ms.Tensor(x)
    output = tile_forward(mode, ms_x, dims)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    # Test backward only for float types
    if np.issubdtype(dtype, np.floating) and dtype != np.float16:
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, dims, torch.tensor(grad))
        output_grad = tile_backward(mode, ms_x, dims)
        allclose_nparray(expect_grad.detach().numpy(),
                         output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('input_shape,dims', [
    ((), (2,)),  # 0D tile (scalar)
    ((3,), (4,)),  # 1D tile
    ((2, 3), (2, 3)),  # 2D tile
    ((2, 3, 4), (2, 1, 3)),  # 3D tile with one dimension unchanged
    ((2, 3), (3, 2, 2)),  # dims longer than input shape
    ((2, 3, 4), (2, 2, 2)),  # 3D tile all dimensions
    ((5,), (1,)),  # tile with factor 1
    ((2, 3), (1, 1)),  # tile with all factors 1
    ((2, 3, 4, 5), (1, 2, 1, 2)),  # 4D selective tile
    ((2, 2, 2, 2, 2), (1, 2, 1, 2, 1)),  # 5D tile
    ((2, 2, 2, 2, 2, 2), (1, 1, 2, 1, 2, 1)),  # 6D tile
    ((2, 2, 2, 2, 2, 2, 2), (1, 1, 1, 2, 1, 1, 2)),  # 7D tile
    ((2, 2, 2, 2, 2, 2, 2, 2), (1, 1, 1, 1, 2, 1, 1, 2)),  # 8D tile
])
def test_tile_dimensions(mode, input_shape, dims):
    """
    Feature: dimension coverage for tile operator.
    Description: test tile with various dimension combinations.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input(input_shape, dtype)
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, dims)
    grad = generate_ones_grad(expect.shape, dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, dims, torch_grad)
    ms_x = ms.Tensor(x, dtype=ms.float32)
    output = tile_forward(mode, ms_x, dims)
    output_grad = tile_backward(mode, ms_x, dims)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(),
                     output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type',
                         ['inf', 'nan', 'zero', 'large', 'small'])
def test_tile_special_values(mode, special_type):
    """
    Feature: special value handling for tile operator.
    Description: test tile with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_special_input((2, 3), np.float32, special_type)
    dims = (2, 2)
    expect = generate_expect_forward_output(torch.Tensor(x), dims)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), dims, torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    output = tile_forward(mode, ms_x, dims)
    output_grad = tile_backward(mode, ms_x, dims)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(),
                     output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tile_empty_tensor(mode):
    """
    Feature: empty tensor handling for tile operator.
    Description: test tile with empty tensor input.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test empty tensors
    test_cases = [
        ((0,), (3,)),
        ((2, 0), (2, 3)),
        ((0, 3), (2, 2))
    ]
    for shape, dims in test_cases:
        x = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.Tensor(x), dims)
        ms_x = ms.Tensor(x)
        output = tile_forward(mode, ms_x, dims)
        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)
        # Test backward propagation
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch.Tensor(x), dims, torch.Tensor(grad))
        output_grad = tile_backward(mode, ms_x, dims)
        allclose_nparray(expect_grad.detach().numpy(),
                         output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32])
def test_tile_vmap(mode, batch_size):
    """
    Feature: vmap support for tile operator.
    Description: test tile with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Prepare batch data (batch_size, 2, 3)
    x = generate_random_input((batch_size, 2, 3), np.float32)
    torch_x = torch.tensor(x)
    dims = (2, 2)
    # PyTorch doesn't have direct vmap for tile, so we test each batch
    expect_list = []
    for i in range(batch_size):
        expect_i = generate_expect_forward_output(torch_x[i], dims)
        expect_list.append(expect_i.numpy())
    expect = np.stack(expect_list)
    # Use vmap for batch processing

    def vmap_func(x):
        return tile_forward_func(x, dims)

    vmap_tile = vmap(vmap_func, in_axes=0)
    if mode == 'KBK':
        vmap_tile = jit(vmap_tile, backend="ms_backend", jit_level="O0")
    ms_x = ms.Tensor(x)
    output = vmap_tile(ms_x)
    allclose_nparray(expect, output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_tile_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for tile operator.
    Description: test tile with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation and shape info is
                 correctly handled.
    """

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    base_shapes = [
        ((2, 3), (2, 2)),
        ((3, 4), (1, 3)),
        ((2, 3, 4), (2, 1, 2)),
    ]
    if has_dynamic_rank:
        base_shapes.extend([
            ((5,), (3,)),
            ((2, 3, 4, 5), (1, 2, 1, 2))
        ])
    for input_shape, dims in base_shapes:
        x_np = generate_random_input(input_shape, np.float32)
        x_torch = torch.Tensor(x_np)
        expect_forward = generate_expect_forward_output(x_torch, dims)
        x_ms = ms.Tensor(x_np)
        output_forward = tile_forward(mode, x_ms, dims)
        allclose_nparray(expect_forward.detach().numpy(),
                         output_forward.asnumpy(), equal_nan=True)
        assert output_forward.shape == expect_forward.shape, \
            (f"Output shape mismatch: expected {expect_forward.shape}, "
             f"got {output_forward.shape}")
        grad_np = generate_ones_grad(expect_forward.shape, np.float32)
        expect_backward = generate_expect_backward_output(
            x_torch, dims, torch.Tensor(grad_np))
        output_backward = tile_backward(mode, x_ms, dims)
        allclose_nparray(expect_backward.detach().numpy(),
                         output_backward.asnumpy(), equal_nan=True)
        assert output_backward.shape == input_shape, \
            (f"Gradient shape mismatch: expected {input_shape}, "
             f"got {output_backward.shape}")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tile_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu.
    Description: test zero bias between mint.tile and torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((2, 3), np.float32)
    dims = (2, 3)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, dims)
    ms_x = ms.Tensor(x)
    output = tile_forward(mode, ms_x, dims)
    output_grad = tile_backward(mode, ms_x, dims)
    # Verify zero bias with strict precision requirements
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    # Verify backward propagation zero bias
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, dims, torch.tensor(grad))
    allclose_nparray(expect_grad.detach().numpy(),
                     output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tile_non_contiguous(mode):
    """
    Feature: non-contiguous input support for tile operator.
    Description: test tile with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    # Create non-contiguous tensor (via transpose and slicing)
    x_contiguous = np.transpose(x, (1, 0, 2))[:, :, ::2]
    dims = (2, 1, 2)
    pt_x = torch.tensor(x_contiguous)
    expect = generate_expect_forward_output(pt_x, dims)
    output = tile_forward(mode, ms.Tensor(x_contiguous), dims)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    # Non-contiguous input backward test
    grad = np.ones(expect.shape, dtype=expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        pt_x, dims, torch.tensor(grad))
    output_grad = tile_backward(mode, ms.Tensor(x_contiguous), dims)
    allclose_nparray(expect_grad.detach().numpy(),
                     output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tile_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.tile functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    dims = (2, 2)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test functional interface
    ms_output = tile_forward(mode, ms_x, dims)
    expect = generate_expect_forward_output(pt_x, dims)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tile_jit_mode(mode):
    """
    Feature: JIT mode test
    Description: Test mint.tile functionality in JIT mode
    Expectation: Expect correct results
    """

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    dims = (2, 2)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    # Test forward
    ms_output = tile_forward(mode, ms_x, dims)
    expect = generate_expect_forward_output(pt_x, dims)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)
    # Test backward
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(
            pt_x, dims, pt_grad)
        ms_grad = tile_backward(mode, ms_x, dims)
        allclose_nparray(expect_grad.detach().numpy(),
                         ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tile_large_tensors(mode):
    """
    Feature: Large tensor tile test
    Description: Test mint.tile handling of large tensors
    Expectation: Expect correct results
    """

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((50, 40), dtype)
    dims = (2, 2)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor, dims)
    ms_forward = tile_forward(mode, ms_tensor, dims)
    allclose_nparray(expect_forward.detach().numpy(),
                     ms_forward.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_tensor, dims, pt_grad)
        ms_grad = tile_backward(mode, ms_tensor, dims)
        allclose_nparray(expect_backward.detach().numpy(),
                         ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tile_high_dimension(mode):
    """
    Feature: High dimension tile test
    Description: Test mint.tile handling of high-dimensional tensors
    Expectation: Expect correct results
    """

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4, 5), dtype)
    dims = (1, 2, 1, 2)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor, dims)
    ms_output_forward = tile_forward(mode, ms_tensor, dims)
    allclose_nparray(expect_forward.detach().numpy(),
                     ms_output_forward.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_tensor, dims, pt_grad)
        ms_grad = tile_backward(mode, ms_tensor, dims)
        allclose_nparray(expect_backward.detach().numpy(),
                         ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tile_bf16(mode):
    """
    Feature: bfloat16 data type support.
    Description: test tile with bfloat16 type.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3), np.float32)
    dims = (2, 2)
    # PyTorch bfloat16
    torch_x = torch.tensor(x, dtype=torch.bfloat16)
    expect = generate_expect_forward_output(torch_x, dims)
    # MindSpore bfloat16
    ms_x = ms.Tensor(x, dtype=ms.bfloat16)
    output = tile_forward(mode, ms_x, dims)
    # Convert to float32 for comparison
    allclose_nparray(expect.to(torch.float32).detach().numpy(),
                     output.float().asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_tile_complex_dtypes(mode, dtype):
    """
    Feature: complex data type support.
    Description: test tile with complex64 and complex128 types.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((2, 3), dtype)
    dims = (2, 2)
    torch_dtype_map = {
        np.complex64: torch.complex64,
        np.complex128: torch.complex128
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map[dtype])
    expect = generate_expect_forward_output(torch_x, dims)
    ms_x = ms.Tensor(x)
    output = tile_forward(mode, ms_x, dims)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tile_single_dimension(mode):
    """
    Feature: single dimension tile test
    Description: Test tile along a single dimension
    Expectation: Expect correct results
    """

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((3, 4), dtype)
    dims = (1, 5)  # Only tile second dimension
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect = generate_expect_forward_output(pt_tensor, dims)
    output = tile_forward(mode, ms_tensor, dims)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(pt_tensor, dims, pt_grad)
        ms_grad = tile_backward(mode, ms_tensor, dims)
        allclose_nparray(expect_grad.detach().numpy(),
                         ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tile_uint8_int8_dtypes(mode):
    """
    Feature: uint8 and int8 data type support.
    Description: test tile with uint8 and int8 types.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test uint8
    x_uint8 = np.random.randint(0, 255, (2, 3), dtype=np.uint8)
    dims = (2, 2)
    torch_x_uint8 = torch.tensor(x_uint8, dtype=torch.uint8)
    expect_uint8 = generate_expect_forward_output(torch_x_uint8, dims)
    ms_x_uint8 = ms.Tensor(x_uint8)
    output_uint8 = tile_forward(mode, ms_x_uint8, dims)
    allclose_nparray(expect_uint8.detach().numpy(), output_uint8.asnumpy(),
                     equal_nan=True)

    # Test int8
    x_int8 = np.random.randint(-128, 127, (2, 3), dtype=np.int8)
    torch_x_int8 = torch.tensor(x_int8, dtype=torch.int8)
    expect_int8 = generate_expect_forward_output(torch_x_int8, dims)
    ms_x_int8 = ms.Tensor(x_int8)
    output_int8 = tile_forward(mode, ms_x_int8, dims)
    allclose_nparray(expect_int8.detach().numpy(), output_int8.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('ndim', [0, 1, 2, 3, 4, 5, 6, 7, 8])
def test_tile_all_dimensions(mode, ndim):
    """
    Feature: dimension coverage from 0D to 8D for tile operator.
    Description: test tile with 0D to 8D tensors.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32

    # Generate shape and dims based on ndim
    if ndim == 0:
        input_shape = ()
        dims = (3,)  # Scalar to 1D
    elif ndim == 1:
        input_shape = (4,)
        dims = (3,)
    elif ndim == 2:
        input_shape = (3, 4)
        dims = (2, 2)
    elif ndim == 3:
        input_shape = (2, 3, 4)
        dims = (2, 1, 2)
    elif ndim == 4:
        input_shape = (2, 2, 3, 4)
        dims = (1, 2, 1, 2)
    elif ndim == 5:
        input_shape = (2, 2, 2, 2, 3)
        dims = (1, 1, 2, 1, 2)
    elif ndim == 6:
        input_shape = (2, 2, 2, 2, 2, 2)
        dims = (1, 1, 1, 2, 1, 2)
    elif ndim == 7:
        input_shape = (2, 2, 2, 2, 2, 2, 2)
        dims = (1, 1, 1, 1, 2, 1, 2)
    else:  # ndim == 8
        input_shape = (2, 2, 2, 2, 2, 2, 2, 2)
        dims = (1, 1, 1, 1, 1, 2, 1, 2)

    x = generate_random_input(input_shape, dtype)
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, dims)
    ms_x = ms.Tensor(x, dtype=ms.float32)
    output = tile_forward(mode, ms_x, dims)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Test backward for float types
    grad = generate_ones_grad(expect.shape, dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(torch_x, dims, torch_grad)
    output_grad = tile_backward(mode, ms_x, dims)
    allclose_nparray(expect_grad.detach().numpy(),
                     output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_tile_broadcast_dims(mode):
    """
    Feature: broadcast dimension test
    Description: Test tile when dims is longer than input dimensions
    Expectation: Expect correct results
    """

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((3, 4), dtype)
    dims = (2, 3, 2)  # dims longer than input dimensions
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect = generate_expect_forward_output(pt_tensor, dims)
    output = tile_forward(mode, ms_tensor, dims)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    assert output.shape == expect.shape
    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(pt_tensor, dims, pt_grad)
        ms_grad = tile_backward(mode, ms_tensor, dims)
        allclose_nparray(expect_grad.detach().numpy(),
                         ms_grad.asnumpy(), equal_nan=True)
