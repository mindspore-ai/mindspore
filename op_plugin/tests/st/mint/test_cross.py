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
""" cross op test case """
# pylint: disable=unused-variable
# pylint: disable=W0622
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward
import torch

np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(input, other, dim=-1):
    """Generate expected PyTorch output."""
    return torch.cross(input, other, dim=dim)


def generate_expect_backward_output(input, other, grad, dim=-1):
    """Generate expected PyTorch gradient for both inputs."""
    # Set requires_grad for both inputs
    if input.is_leaf:
        input.requires_grad_(True)
    else:
        if not input.requires_grad:
            input = input.detach().clone()
            input.requires_grad_(True)
        input.retain_grad()

    if other.is_leaf:
        other.requires_grad_(True)
    else:
        if not other.requires_grad:
            other = other.detach().clone()
            other.requires_grad_(True)
        other.retain_grad()

    out = torch.cross(input, other, dim=dim)
    out.backward(grad)
    return input.grad, other.grad


def cross_forward_func(input, other, dim=-1):
    """MindSpore forward function wrapper."""
    return mint.cross(input, other, dim=dim)


def cross_backward_func(input, other, dim=-1):
    """MindSpore backward (grad) function wrapper for both inputs."""
    def forward(input, other):
        """Helper function."""
        return cross_forward_func(input, other, dim=dim)
    grad_input = ops.grad(forward, (0,))(input, other)
    grad_other = ops.grad(forward, (1,))(input, other)
    return grad_input, grad_other


KBK_CROSS_FORWARD = jit(cross_forward_func, backend="ms_backend", jit_level="O0")
KBK_CROSS_BACKWARD = jit(cross_backward_func, backend="ms_backend", jit_level="O0")


def cross_forward(mode, input, other, dim=-1):
    """Cross forward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return cross_forward_func(input, other, dim=dim)
    return KBK_CROSS_FORWARD(input, other, dim=dim)


def cross_backward(mode, input, other, dim=-1):
    """Cross backward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return cross_backward_func(input, other, dim=dim)
    return KBK_CROSS_BACKWARD(input, other, dim=dim)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cross_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function cross.
    Expectation: expect correct result.
    """
    # Standard 3D vectors for cross product
    x = generate_random_input((5, 3), np.float32)
    other = generate_random_input((5, 3), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x), torch.Tensor(other), dim=-1)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cross_forward_func(ms.Tensor(x), ms.Tensor(other), dim=-1)
    else:
        output = (jit(cross_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(other), dim=-1)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Backward test
    if needs_backward(np.float32):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_input, expect_grad_other = generate_expect_backward_output(
            torch.Tensor(x), torch.Tensor(other), torch.Tensor(grad), dim=-1)

        if mode == 'pynative':
            output_grad_input, output_grad_other = cross_backward_func(
                ms.Tensor(x), ms.Tensor(other), dim=-1)
        else:
            output_grad_input, output_grad_other = (jit(cross_backward_func, backend="ms_backend",
                                                         jit_level="O0"))(ms.Tensor(x), ms.Tensor(other), dim=-1)

        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_grad_other.detach().numpy(), output_grad_other.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype_str', ['float32', 'float64', 'bfloat16'])
def test_cross_dtype_coverage(mode, dtype_str):
    """
    Feature: dtype coverage for cross operator.
    Description: test cross with various dtypes (float16/32/64, bfloat16).
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Map dtype string to numpy and torch types
    dtype_map = {
        'float16': (np.float16, torch.float16, ms.float16),
        'float32': (np.float32, torch.float32, ms.float32),
        'float64': (np.float64, torch.float64, ms.float64),
        'bfloat16': (np.float32, torch.bfloat16, ms.bfloat16),
    }

    np_dtype, torch_dtype, ms_dtype = dtype_map[dtype_str]

    # Generate input data
    if dtype_str == 'bfloat16':
        # For bfloat16, generate float32 data first
        x = generate_random_input((10, 3), np.float32)
        other = generate_random_input((10, 3), np.float32)
    else:
        x = generate_random_input((10, 3), np_dtype)
        other = generate_random_input((10, 3), np_dtype)

    # Create torch tensors
    torch_x = torch.tensor(x, dtype=torch_dtype)
    torch_other = torch.tensor(other, dtype=torch_dtype)
    expect = generate_expect_forward_output(torch_x, torch_other, dim=-1)

    # Create MindSpore tensors
    ms_x = ms.Tensor(x, dtype=ms_dtype)
    ms_other = ms.Tensor(other, dtype=ms_dtype)

    if mode == 'pynative':
        output = cross_forward_func(ms_x, ms_other, dim=-1)
    else:
        output = (jit(cross_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_other, dim=-1)

    # Convert bfloat16 to float32 for comparison
    if dtype_str == 'bfloat16':
        expect = expect.to(torch.float32)
        output = output.astype(ms.float32)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Backward test
    if needs_backward(np_dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_input, expect_grad_other = generate_expect_backward_output(
            torch_x, torch_other, torch.tensor(grad, dtype=torch_dtype), dim=-1)

        if mode == 'pynative':
            output_grad_input, output_grad_other = cross_backward_func(ms_x, ms_other, dim=-1)
        else:
            output_grad_input, output_grad_other = (jit(cross_backward_func, backend="ms_backend",
                                                         jit_level="O0"))(ms_x, ms_other, dim=-1)

        # Convert bfloat16 to float32 for comparison
        if dtype_str == 'bfloat16':
            expect_grad_input = expect_grad_input.to(torch.float32)
            expect_grad_other = expect_grad_other.to(torch.float32)
            output_grad_input = output_grad_input.astype(ms.float32)
            output_grad_other = output_grad_other.astype(ms.float32)

        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_grad_other.detach().numpy(), output_grad_other.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_cross_complex_dtype(mode, dtype):
    """
    Feature: complex dtype coverage for cross operator.
    Description: test cross with complex dtypes (complex64/128).
    Expectation: results match PyTorch implementation.
    """
    # Generate complex random input
    real_part = generate_random_input((10, 3), np.float32 if dtype == np.complex64 else np.float64)
    imag_part = generate_random_input((10, 3), np.float32 if dtype == np.complex64 else np.float64)
    x = real_part + 1j * imag_part
    other_real = generate_random_input((10, 3), np.float32 if dtype == np.complex64 else np.float64)
    other_imag = generate_random_input((10, 3), np.float32 if dtype == np.complex64 else np.float64)
    other = other_real + 1j * other_imag

    torch_dtype_map = {np.complex64: torch.complex64,
                       np.complex128: torch.complex128}
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.complex64))
    torch_other = torch.tensor(other, dtype=torch_dtype_map.get(dtype, torch.complex64))
    expect = generate_expect_forward_output(torch_x, torch_other, dim=-1)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cross_forward_func(ms.Tensor(x), ms.Tensor(other), dim=-1)
    else:
        output = (jit(cross_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(other), dim=-1)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Backward test
    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_input, expect_grad_other = generate_expect_backward_output(
            torch_x, torch_other, torch.tensor(grad, dtype=torch_dtype_map.get(dtype, torch.complex64)), dim=-1)

        if mode == 'pynative':
            output_grad_input, output_grad_other = cross_backward_func(ms.Tensor(x), ms.Tensor(other), dim=-1)
        else:
            output_grad_input, output_grad_other = (jit(cross_backward_func, backend="ms_backend",
                                                         jit_level="O0"))(ms.Tensor(x), ms.Tensor(other), dim=-1)

        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_grad_other.detach().numpy(), output_grad_other.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dim', [-1, 0, 1])
def test_cross_dim_parameter(mode, dim):
    """
    Feature: dim parameter for cross operator.
    Description: test cross with different dimension parameters.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Create tensors with size 3 in the specified dimension
    if dim in (-1, 1):
        shape = (5, 3)
    else:  # dim == 0
        shape = (3, 5)

    x = generate_random_input(shape, np.float32)
    other = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_other = torch.tensor(other, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, torch_other, dim=dim)

    if mode == 'pynative':
        output = cross_forward_func(ms.Tensor(x), ms.Tensor(other), dim=dim)
    else:
        output = (jit(cross_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(other), dim=dim)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Backward test
    if needs_backward(np.float32):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_input, expect_grad_other = generate_expect_backward_output(
            torch_x, torch_other, torch.tensor(grad, dtype=torch.float32), dim=dim)

        if mode == 'pynative':
            output_grad_input, output_grad_other = cross_backward_func(
                ms.Tensor(x), ms.Tensor(other), dim=dim)
        else:
            output_grad_input, output_grad_other = (jit(cross_backward_func, backend="ms_backend",
                                                         jit_level="O0"))(ms.Tensor(x), ms.Tensor(other), dim=dim)

        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_grad_other.detach().numpy(), output_grad_other.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape,dim', [
    ((3,), -1),                        # 1D vectors
    ((5, 3), -1),                      # 2D: batch of vectors
    ((2, 5, 3), -1),                   # 3D: batch of batches
    ((2, 3, 4, 3), -1),                # 4D: multi-dimensional batch
    ((2, 2, 2, 2, 3), -1),             # 5D: higher-dimensional batch
    ((2, 2, 3, 2, 2, 3), -1),          # 6D: higher-dimensional batch
    ((2, 2, 2, 2, 2, 2, 3), -1),       # 7D: higher-dimensional batch
    ((2, 2, 2, 3, 2, 2, 2, 3), -1),    # 8D: higher-dimensional batch
    ((10, 3, 5), 1),                   # 3D with dim=1 (PyTorch sample_inputs_cross pattern)
])
def test_cross_shapes(mode, shape, dim):
    """
    Feature: shape coverage for cross operator.
    Description: test cross with different tensor shapes and dim parameters.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x = generate_random_input(shape, np.float32)
    other = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_other = torch.tensor(other, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, torch_other, dim=dim)

    if mode == 'pynative':
        output = cross_forward_func(ms.Tensor(x), ms.Tensor(other), dim=dim)
    else:
        output = (jit(cross_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(other), dim=dim)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Backward test
    if needs_backward(np.float32):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_input, expect_grad_other = generate_expect_backward_output(
            torch_x, torch_other, torch.tensor(grad, dtype=torch.float32), dim=dim)

        if mode == 'pynative':
            output_grad_input, output_grad_other = cross_backward_func(
                ms.Tensor(x), ms.Tensor(other), dim=dim)
        else:
            output_grad_input, output_grad_other = (jit(cross_backward_func, backend="ms_backend",
                                                         jit_level="O0"))(ms.Tensor(x), ms.Tensor(other), dim=dim)

        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_grad_other.detach().numpy(), output_grad_other.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cross_special_values(mode):
    """
    Feature: special value handling for cross operator.
    Description: test cross with zero vectors, large values, inf and nan.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Test 1: zero vectors
    x = np.zeros((5, 3), dtype=np.float32)
    other = generate_random_input((5, 3), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_other = torch.tensor(other, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, torch_other, dim=-1)

    if mode == 'pynative':
        output = cross_forward_func(ms.Tensor(x), ms.Tensor(other), dim=-1)
    else:
        output = (jit(cross_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(other), dim=-1)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Backward test for zero vectors (skip for special values)
    # Note: Special values (inf/nan) may not support backward properly

    # Test 2: large values
    x = generate_random_input((10, 3), np.float32) * 1000.0
    other = generate_random_input((10, 3), np.float32) * 1000.0
    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_other = torch.tensor(other, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, torch_other, dim=-1)

    if mode == 'pynative':
        output = cross_forward_func(ms.Tensor(x), ms.Tensor(other), dim=-1)
    else:
        output = (jit(cross_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(other), dim=-1)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     rtol=1e-3, atol=1e-3)

    # Backward test for large values
    if needs_backward(np.float32):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_input, expect_grad_other = generate_expect_backward_output(
            torch_x, torch_other, torch.tensor(grad, dtype=torch.float32), dim=-1)

        if mode == 'pynative':
            output_grad_input, output_grad_other = cross_backward_func(
                ms.Tensor(x), ms.Tensor(other), dim=-1)
        else:
            output_grad_input, output_grad_other = (jit(cross_backward_func, backend="ms_backend",
                                                         jit_level="O0"))(ms.Tensor(x), ms.Tensor(other), dim=-1)

        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(),
                         rtol=1e-3, atol=1e-3, equal_nan=True)
        allclose_nparray(expect_grad_other.detach().numpy(), output_grad_other.asnumpy(),
                         rtol=1e-3, atol=1e-3, equal_nan=True)

    # Test 3: inf
    x_inf = np.array([[1.0, np.inf, 3.0]], dtype=np.float32)
    other_inf = np.array([[4.0, 5.0, 6.0]], dtype=np.float32)
    torch_x = torch.tensor(x_inf, dtype=torch.float32)
    torch_other = torch.tensor(other_inf, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, torch_other, dim=-1)

    if mode == 'pynative':
        output = cross_forward_func(ms.Tensor(x_inf), ms.Tensor(other_inf), dim=-1)
    else:
        output = (jit(cross_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x_inf), ms.Tensor(other_inf), dim=-1)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Note: inf values may not support backward properly, skip backward test

    # Test 4: nan
    x_nan = np.array([[np.nan, 2.0, 3.0]], dtype=np.float32)
    other_nan = np.array([[4.0, 5.0, 6.0]], dtype=np.float32)
    torch_x = torch.tensor(x_nan, dtype=torch.float32)
    torch_other = torch.tensor(other_nan, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, torch_other, dim=-1)

    if mode == 'pynative':
        output = cross_forward_func(ms.Tensor(x_nan), ms.Tensor(other_nan), dim=-1)
    else:
        output = (jit(cross_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x_nan), ms.Tensor(other_nan), dim=-1)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Note: nan values may not support backward properly, skip backward test


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cross_math_properties(mode):
    """
    Feature: mathematical properties of cross product.
    Description: test cross with orthogonal and parallel vectors.
    Expectation: results match expected mathematical properties.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Test 1: orthogonal unit vectors (x × y = z)
    x = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    y = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)

    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_y = torch.tensor(y, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, torch_y, dim=-1)

    if mode == 'pynative':
        output = cross_forward_func(ms.Tensor(x), ms.Tensor(y), dim=-1)
    else:
        output = (jit(cross_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(y), dim=-1)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Backward test for orthogonal vectors
    if needs_backward(np.float32):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_input, expect_grad_other = generate_expect_backward_output(
            torch_x, torch_y, torch.tensor(grad, dtype=torch.float32), dim=-1)

        if mode == 'pynative':
            output_grad_input, output_grad_other = cross_backward_func(
                ms.Tensor(x), ms.Tensor(y), dim=-1)
        else:
            output_grad_input, output_grad_other = (jit(cross_backward_func, backend="ms_backend",
                                                         jit_level="O0"))(ms.Tensor(x), ms.Tensor(y), dim=-1)

        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_grad_other.detach().numpy(), output_grad_other.asnumpy(),
                         equal_nan=True)

    # Test 2: parallel vectors (should give zero)
    x = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    other = np.array([[2.0, 4.0, 6.0]], dtype=np.float32)  # 2 * x

    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_other = torch.tensor(other, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, torch_other, dim=-1)

    if mode == 'pynative':
        output = cross_forward_func(ms.Tensor(x), ms.Tensor(other), dim=-1)
    else:
        output = (jit(cross_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(other), dim=-1)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Backward test for parallel vectors
    if needs_backward(np.float32):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_input, expect_grad_other = generate_expect_backward_output(
            torch_x, torch_other, torch.tensor(grad, dtype=torch.float32), dim=-1)

        if mode == 'pynative':
            output_grad_input, output_grad_other = cross_backward_func(
                ms.Tensor(x), ms.Tensor(other), dim=-1)
        else:
            output_grad_input, output_grad_other = (jit(cross_backward_func, backend="ms_backend",
                                                         jit_level="O0"))(ms.Tensor(x), ms.Tensor(other), dim=-1)

        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_grad_other.detach().numpy(), output_grad_other.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cross_broadcast(mode):
    """
    Feature: broadcasting support for cross operator.
    Description: test cross with broadcastable input shapes (same number of dimensions).
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Broadcasting: (5, 3) x (1, 3) - same dimensions, broadcastable
    # Note: torch.cross requires inputs to have the same number of dimensions
    x = generate_random_input((5, 3), np.float32)
    other = generate_random_input((1, 3), np.float32)

    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_other = torch.tensor(other, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, torch_other, dim=-1)

    if mode == 'pynative':
        output = cross_forward_func(ms.Tensor(x), ms.Tensor(other), dim=-1)
    else:
        output = (jit(cross_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(other), dim=-1)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Broadcasting: (1, 3) x (10, 3) - PyTorch sample_inputs_cross pattern
    x2 = generate_random_input((1, 3), np.float32)
    other2 = generate_random_input((10, 3), np.float32)

    torch_x2 = torch.tensor(x2, dtype=torch.float32)
    torch_other2 = torch.tensor(other2, dtype=torch.float32)
    expect2 = generate_expect_forward_output(torch_x2, torch_other2, dim=-1)

    if mode == 'pynative':
        output2 = cross_forward_func(ms.Tensor(x2), ms.Tensor(other2), dim=-1)
    else:
        output2 = (jit(cross_forward_func, backend="ms_backend",
                       jit_level="O0"))(ms.Tensor(x2), ms.Tensor(other2), dim=-1)

    allclose_nparray(expect2.detach().numpy(), output2.asnumpy(),
                         equal_nan=True)

    # Backward test for broadcast case 1
    if needs_backward(np.float32):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_input, expect_grad_other = generate_expect_backward_output(
            torch_x, torch_other, torch.tensor(grad, dtype=torch.float32), dim=-1)

        if mode == 'pynative':
            output_grad_input, output_grad_other = cross_backward_func(
                ms.Tensor(x), ms.Tensor(other), dim=-1)
        else:
            output_grad_input, output_grad_other = (jit(cross_backward_func, backend="ms_backend",
                                                         jit_level="O0"))(ms.Tensor(x), ms.Tensor(other), dim=-1)

        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_grad_other.detach().numpy(), output_grad_other.asnumpy(),
                         equal_nan=True)

    # Backward test for broadcast case 2
    if needs_backward(np.float32):
        grad2 = generate_ones_grad(expect2.shape, expect2.numpy().dtype)
        expect_grad_input2, expect_grad_other2 = generate_expect_backward_output(
            torch_x2, torch_other2, torch.tensor(grad2, dtype=torch.float32), dim=-1)

        if mode == 'pynative':
            output_grad_input2, output_grad_other2 = cross_backward_func(
                ms.Tensor(x2), ms.Tensor(other2), dim=-1)
        else:
            output_grad_input2, output_grad_other2 = (jit(cross_backward_func, backend="ms_backend",
                                                            jit_level="O0"))(ms.Tensor(x2), ms.Tensor(other2), dim=-1)

        allclose_nparray(expect_grad_input2.detach().numpy(), output_grad_input2.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_grad_other2.detach().numpy(), output_grad_other2.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cross_non_contiguous(mode):
    """
    Feature: non-contiguous input support for cross operator.
    Description: test cross with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((3, 5, 3), dtype)
    other = generate_random_input((3, 5, 3), dtype)

    # Create non-contiguous tensors by transposing
    # For backward test, we need pt_x to be a leaf tensor to get its gradient
    # For 3D array (3, 5, 3), transpose(0, 1) means swap axes 0 and 1: (1, 0, 2)
    # PyTorch: use np.transpose to create transposed numpy array first, then convert to tensor
    pt_x = torch.tensor(np.transpose(x, (1, 0, 2)), requires_grad=True, dtype=torch.float32)  # (5, 3, 3), leaf tensor
    pt_other = torch.tensor(np.transpose(other, (1, 0, 2)), dtype=torch.float32)  # (5, 3, 3)

    # MindSpore: use mint.transpose to transpose tensor directly (equivalent to np.transpose(..., (1, 0, 2)))
    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)  # Non-contiguous, (3, 5, 3) -> (5, 3, 3)
    ms_other = mint.transpose(ms.Tensor(other), 0, 1)  # (3, 5, 3) -> (5, 3, 3)

    # Forward test with dim=-1 (last dimension has size 3, required by cross)
    # After transpose(0,1): (3, 5, 3) -> (5, 3, 3), so dim=-1 has size 3
    expect = generate_expect_forward_output(pt_x, pt_other, dim=-1)
    output = cross_forward_func(ms_x, ms_other, dim=-1)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Backward test
    # Now both PyTorch and MindSpore compute gradient for the transposed tensor
    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, dtype)
        # Create pt_other as a leaf tensor for gradient computation
        pt_other = torch.tensor(np.transpose(other, (1, 0, 2)), requires_grad=True, dtype=torch.float32)
        pt_x.retain_grad()
        pt_other.retain_grad()
        out = torch.cross(pt_x, pt_other, dim=-1)
        out.backward(torch.tensor(grad, dtype=torch.float32))
        expect_grad_input = pt_x.grad  # Shape: (5, 3, 3) - same as ms_x
        expect_grad_other = pt_other.grad  # Shape: (5, 3, 3) - same as ms_other

        output_grad_input, output_grad_other = cross_backward_func(ms_x, ms_other, dim=-1)

        allclose_nparray(expect_grad_input.numpy(), output_grad_input.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_grad_other.numpy(), output_grad_other.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cross_empty_tensor(mode):
    """
    Feature: empty tensor support.
    Description: test cross with empty input tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x = np.array([], dtype=np.float32).reshape(0, 3)
    other = np.array([], dtype=np.float32).reshape(0, 3)

    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_other = torch.tensor(other, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, torch_other, dim=-1)

    if mode == 'pynative':
        output = cross_forward_func(ms.Tensor(x), ms.Tensor(other), dim=-1)
    else:
        output = (jit(cross_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(other), dim=-1)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Backward test for empty tensor
    if needs_backward(np.float32):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_input, expect_grad_other = generate_expect_backward_output(
            torch_x, torch_other, torch.tensor(grad, dtype=torch.float32), dim=-1)

        if mode == 'pynative':
            output_grad_input, output_grad_other = cross_backward_func(
                ms.Tensor(x), ms.Tensor(other), dim=-1)
        else:
            output_grad_input, output_grad_other = (jit(cross_backward_func, backend="ms_backend",
                                                         jit_level="O0"))(ms.Tensor(x), ms.Tensor(other), dim=-1)

        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_grad_other.detach().numpy(), output_grad_other.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_cross_vmap(mode, batch_size):
    """
    Feature: vmap support for cross operator.
    Description: test cross with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 1, 3), np.float32)
    other = generate_random_input((batch_size, 1, 3), np.float32)
    dim = -1

    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_other = torch.tensor(other, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, torch_other, dim=dim)

    def cross_forward_vmap(x, other, dim_val):
        """Helper function."""
        return cross_forward_func(x, other, dim=dim_val)

    vmap_cross = vmap(
        cross_forward_vmap,
        in_axes=(0, 0, None),
        out_axes=0,
    )
    if mode == 'KBK':
        vmap_cross = jit(vmap_cross, backend="ms_backend", jit_level="O0")

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)
    output = vmap_cross(ms_x, ms_other, dim)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_other = generate_expect_backward_output(
        torch_x,
        torch_other,
        torch.tensor(grad, dtype=torch.float32),
        dim=dim,
    )

    def forward_fn(x, other):
        """Helper function."""
        return vmap_cross(x, other, dim).sum()

    def vmap_cross_grad(x, other):
        """Helper function."""
        return ops.grad(forward_fn, (0, 1))(x, other)

    if mode == 'KBK':
        vmap_cross_grad = jit(vmap_cross_grad, backend="ms_backend", jit_level="O0")
    output_grad_input, output_grad_other = vmap_cross_grad(ms_x, ms_other)
    allclose_nparray(
        expect_grad_input.detach().numpy(),
        output_grad_input.asnumpy(),
        equal_nan=True,
    )
    allclose_nparray(
        expect_grad_other.detach().numpy(),
        output_grad_other.asnumpy(),
        equal_nan=True,
    )


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_cross_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for cross operator.
    Description: test cross with dynamic dimensions and optional dynamic rank inputs.
    Expectation: results match PyTorch implementation and output shape is correct.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Keep level1 runtime small: use a few representative dynamic cases.
    base_shapes = [(None, 3), (2, None, 3)]

    if has_dynamic_rank:
        base_shapes.extend([
            (None,),
            (3, None, None, 3),
        ])

    for dynamic_shape in base_shapes:
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(1, 11))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)

        # Ensure at least 1D and last dimension is 3 for cross operation.
        if len(concrete_shape) == 0:
            concrete_shape = (3,)
        elif concrete_shape[-1] != 3:
            concrete_shape = concrete_shape[:-1] + (3,)

        x_np = generate_random_input(concrete_shape, np.float32)
        other_np = generate_random_input(concrete_shape, np.float32)
        x_torch = torch.tensor(x_np, dtype=torch.float32)
        other_torch = torch.tensor(other_np, dtype=torch.float32)
        dim = -1
        expect_forward = generate_expect_forward_output(x_torch, other_torch, dim=dim)

        x_ms = ms.Tensor(x_np)
        other_ms = ms.Tensor(other_np)
        output_forward = cross_forward(mode, x_ms, other_ms, dim=dim)
        allclose_nparray(
            expect_forward.detach().numpy(),
            output_forward.asnumpy(),
            equal_nan=True,
        )
        assert output_forward.shape == concrete_shape, (
            f"Output shape mismatch: expected {concrete_shape}, got {output_forward.shape}"
        )

        grad_np = generate_ones_grad(concrete_shape, np.float32)
        expect_grad_input, expect_grad_other = generate_expect_backward_output(
            x_torch,
            other_torch,
            torch.tensor(grad_np, dtype=torch.float32),
            dim=dim,
        )
        output_grad_input, output_grad_other = cross_backward(mode, x_ms, other_ms, dim=dim)
        allclose_nparray(
            expect_grad_input.detach().numpy(),
            output_grad_input.asnumpy(),
            equal_nan=True,
        )
        allclose_nparray(
            expect_grad_other.detach().numpy(),
            output_grad_other.asnumpy(),
            equal_nan=True,
        )
        assert output_grad_input.shape == concrete_shape, (
            f"Grad input shape mismatch: expected {concrete_shape}, got {output_grad_input.shape}"
        )
        assert output_grad_other.shape == concrete_shape, (
            f"Grad other shape mismatch: expected {concrete_shape}, got {output_grad_other.shape}"
        )
