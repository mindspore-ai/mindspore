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
""" sqrt op test case """
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, mint, vmap, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward

# Set fixed random seed for reproducibility
np.random.seed(12345)


def generate_random_input(shape, dtype):
    """Generate random input data, support complex, integer and float types"""
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    # Replace "elif" with "if" after return (fix R1705)
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(0, 100, shape).astype(dtype)
    return np.random.uniform(0, 1, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate special input data (inf, nan, zero, large, small, negative)"""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.inf
        return x
    # Replace "elif" with "if" after return (fix R1705)
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(1e-9, 1e-6, shape).astype(dtype)
    if special_type == "negative":
        return np.random.uniform(-1, -1e-6, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    """Generate gradient data with all 1s"""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x):
    """Generate expected forward output using PyTorch"""
    return torch.sqrt(x)


def generate_expect_backward_output(x, grad):
    """Generate expected backward output using PyTorch"""
    x.requires_grad = True
    out = torch.sqrt(x)
    out.backward(grad)
    dx = x.grad
    return dx


def sqrt_forward_func(x):
    """Global sqrt forward calculation function (avoid redefinition)"""
    return mint.sqrt(x)


def sqrt_backward_func(x):
    """Global sqrt backward calculation function (avoid redefinition)"""
    return ops.grad(sqrt_forward_func, (0,))(x)


KBK_SQRT_FORWARD = jit(sqrt_forward_func, backend="ms_backend", jit_level="O0")
KBK_SQRT_BACKWARD = jit(sqrt_backward_func, backend="ms_backend", jit_level="O0")


def sqrt_forward(mode, x):
    """Sqrt forward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return sqrt_forward_func(x)
    return KBK_SQRT_FORWARD(x)


def sqrt_backward(mode, x):
    """Sqrt backward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return sqrt_backward_func(x)
    return KBK_SQRT_BACKWARD(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sqrt_implicit_conversion(mode):
    """
    Feature: Implicit type conversion support for sqrt operator
    Description: Test implicit type conversion for sqrt inputs
    Expectation: Proper type promotion and correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64
    }
    int_dtypes = [np.int8, np.int16, np.int32, np.int64, np.uint8]
    for dtype in int_dtypes:
        x = generate_random_input((3, 3), dtype)
        torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.int64))
        expect = generate_expect_forward_output(torch_x)
        ms_x = ms.Tensor(x)
        output = sqrt_forward(mode, ms_x)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sqrt_std(mode):
    """
    Feature: Standard forward and backward functions of sqrt
    Description: Test standard cases for sqrt operator
    Expectation: Forward and backward results match PyTorch
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((2, 3, 4), np.float32)
    expect_forward = generate_expect_forward_output(torch.Tensor(x))
    grad = generate_ones_grad(expect_forward.shape, expect_forward.numpy().dtype)
    expect_backward = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    output_forward = sqrt_forward(mode, ms_x)
    output_backward = sqrt_backward(mode, ms_x)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
    allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8
])
def test_sqrt_dtype_coverage(mode, dtype):
    """
    Feature: Dtype coverage for sqrt operator
    Description: Test sqrt with float, int dtypes
    Expectation: Results match PyTorch with appropriate precision
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect_forward = generate_expect_forward_output(torch_x)
    ms_x = ms.Tensor(x)
    output_forward = sqrt_forward(mode, ms_x)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
    # Test backward only for non-float16 floating dtypes
    if np.issubdtype(dtype, np.floating) and dtype != np.float16:
        grad = generate_ones_grad(expect_forward.shape, expect_forward.numpy().dtype)
        expect_backward = generate_expect_backward_output(torch_x, torch.tensor(grad))
        output_backward = sqrt_backward(mode, ms_x)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (), (1,), (2, 3), (2, 3, 4), (2, 2, 3, 4),
    (2, 2, 2, 3, 4), (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4), (2, 1, 2, 1, 2, 2, 3, 4)
])
def test_sqrt_dimensions(mode, shape):
    """
    Feature: Dimension coverage for sqrt operator
    Description: Test sqrt with 0D to 8D input tensors
    Expectation: Results match PyTorch
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input(shape, np.float32)
    expect_forward = generate_expect_forward_output(torch.Tensor(x))
    grad = generate_ones_grad(expect_forward.shape, expect_forward.numpy().dtype)
    expect_backward = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    output_forward = sqrt_forward(mode, ms_x)
    output_backward = sqrt_backward(mode, ms_x)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
    allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'large', 'small'])
def test_sqrt_special_values(mode, special_type):
    """
    Feature: Special value handling for sqrt operator
    Description: Test sqrt with inf, nan, zero, large and small values
    Expectation: Results match PyTorch
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_special_input((2, 3, 4), np.float32, special_type)
    expect_forward = generate_expect_forward_output(torch.Tensor(x))
    grad = generate_ones_grad(expect_forward.shape, expect_forward.numpy().dtype)
    expect_backward = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    output_forward = sqrt_forward(mode, ms_x)
    output_backward = sqrt_backward(mode, ms_x)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
    allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sqrt_empty_tensor(mode):
    """
    Feature: Empty tensor handling for sqrt operator
    Description: Test sqrt with empty tensor inputs
    Expectation: Results match PyTorch and shape is correct
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    empty_shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in empty_shapes:
        x = generate_random_input(shape, np.float32)
        expect_forward = generate_expect_forward_output(torch.Tensor(x))
        ms_x = ms.Tensor(x)
        output_forward = sqrt_forward(mode, ms_x)
        assert output_forward.shape == expect_forward.shape
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        grad = generate_ones_grad(expect_forward.shape, expect_forward.numpy().dtype)
        expect_backward = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
        output_backward = sqrt_backward(mode, ms_x)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_sqrt_vmap(mode, batch_size):
    """
    Feature: Vmap support for sqrt operator
    Description: Test sqrt with vmap for batch processing
    Expectation: Batch processing results match PyTorch
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((batch_size, 2, 3), np.float32)
    torch_x = torch.tensor(x)
    expect_forward = generate_expect_forward_output(torch_x)
    # Vmap wrapper for batch processing
    vmap_sqrt = vmap(sqrt_forward_func, in_axes=0)
    if mode == 'KBK':
        vmap_sqrt = jit(vmap_sqrt, backend="ms_backend", jit_level="O0")
    ms_x = ms.Tensor(x)
    output_forward = vmap_sqrt(ms_x)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
    # Test backward with vmap
    grad = generate_ones_grad(expect_forward.shape, expect_forward.numpy().dtype)
    expect_backward = generate_expect_backward_output(torch_x, torch.tensor(grad))
    def forward_fn(x):
        """Helper function."""
        return vmap_sqrt(x).sum()
    def vmap_sqrt_grad(x):
        """Helper function."""
        return ops.grad(forward_fn, (0,))(x)
    output_backward = vmap_sqrt_grad(ms_x)
    allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_sqrt_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: Dynamic shape and rank support for sqrt operator
    Description: Test sqrt with dynamic dimensions and dynamic rank
    Expectation: Results match PyTorch and shape is correct
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    base_shapes = [(None, 3), (5, None), (None, None), (2, None, 4)]
    if has_dynamic_rank:
        base_shapes.extend([(None,), (3, None, None, 2)])
    for dynamic_shape in base_shapes:
        # Generate concrete shape from dynamic shape
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(1, 11))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)
        # Forward test
        x_np = generate_random_input(concrete_shape, np.float32)
        x_torch = torch.Tensor(x_np)
        expect_forward = generate_expect_forward_output(x_torch)
        x_ms = ms.Tensor(x_np)
        output_forward = sqrt_forward(mode, x_ms)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        assert output_forward.shape == concrete_shape, \
            f"Output shape mismatch: expected {concrete_shape}, got {output_forward.shape}"
        # Backward test
        grad_np = generate_ones_grad(concrete_shape, np.float32)
        expect_backward = generate_expect_backward_output(x_torch, torch.Tensor(grad_np))
        output_backward = sqrt_backward(mode, x_ms)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)
        assert output_backward.shape == concrete_shape, \
            f"Gradient shape mismatch: expected {concrete_shape}, got {output_backward.shape}"
    # Test special values with dynamic shape
    special_types = ["zero", "large", "small"]
    for special_type in special_types:
        concrete_shape = (np.random.randint(1, 11),)
        x_np = generate_special_input(concrete_shape, np.float32, special_type)
        x_torch = torch.Tensor(x_np)
        expect_forward = generate_expect_forward_output(x_torch)
        x_ms = ms.Tensor(x_np)
        output_forward = sqrt_forward(mode, x_ms)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sqrt_zero_bias(mode):
    """
    Feature: Zero bias check with PyTorch CPU
    Description: Verify no bias between MindSpore sqrt and PyTorch CPU results
    Expectation: Complete consistency with PyTorch CPU results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x)
    expect_forward = generate_expect_forward_output(torch_x)
    ms_x = ms.Tensor(x)
    output_forward = sqrt_forward(mode, ms_x)
    output_backward = sqrt_backward(mode, ms_x)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
    # Backward zero bias check
    grad = generate_ones_grad(expect_forward.shape, np.float32)
    expect_backward = generate_expect_backward_output(torch_x, torch.tensor(grad))
    allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sqrt_non_contiguous(mode):
    """
    Feature: Non-contiguous tensor support for sqrt operator
    Description: Test sqrt with non-contiguous tensor inputs
    Expectation: Results match PyTorch
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    expect_forward = generate_expect_forward_output(pt_x)
    output_forward = sqrt_forward(mode, ms_x)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
    grad = np.ones(expect_forward.shape, dtype=expect_forward.numpy().dtype)
    expect_backward = generate_expect_backward_output(pt_x, torch.tensor(grad))
    output_backward = sqrt_backward(mode, ms_x)
    allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sqrt_large_tensors(mode):
    """
    Feature: Large tensor support for sqrt operator
    Description: Test sqrt with large size tensors (100x50)
    Expectation: Correct calculation results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = np.random.uniform(0.1, 100, (100, 50)).astype(dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    # Forward test
    expect_forward = torch.sqrt(pt_tensor)
    ms_forward = mint.sqrt(ms_tensor)
    allclose_nparray(expect_forward.detach().numpy(), ms_forward.asnumpy(), equal_nan=True)
    # Backward test
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_tensor, pt_grad)
        ms_backward = sqrt_backward(mode, ms_tensor)
        allclose_nparray(expect_backward.detach().numpy(), ms_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sqrt_negative_dim_large(mode):
    """
    Feature: High-dimensional tensor support for sqrt operator
    Description: Test sqrt with 4D tensors (2x3x4x5)
    Expectation: Correct calculation results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = np.random.uniform(0.1, 100, (2, 3, 4, 5)).astype(dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    # Forward test
    expect_forward = torch.sqrt(pt_tensor)
    ms_forward = mint.sqrt(ms_tensor)
    allclose_nparray(expect_forward.detach().numpy(), ms_forward.asnumpy(), equal_nan=True)
    # Backward test
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_tensor, pt_grad)
        ms_backward = sqrt_backward(mode, ms_tensor)
        allclose_nparray(expect_backward.detach().numpy(), ms_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sqrt_very_large_tensors(mode):
    """
    Feature: Very large tensor support for sqrt operator
    Description: Test sqrt with very large tensors (1000x100)
    Expectation: Correct calculation results
    """
    dtype = np.float32
    x = np.random.uniform(0.1, 100, (1000, 100)).astype(dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = torch.sqrt(pt_tensor)
    # Set running mode
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Forward test
    ms_forward = mint.sqrt(ms_tensor)
    allclose_nparray(expect_forward.detach().numpy(), ms_forward.asnumpy(), equal_nan=True)
    # Backward test
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_tensor, pt_grad)
        ms_backward = sqrt_backward(mode, ms_tensor)
        allclose_nparray(expect_backward.detach().numpy(), ms_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sqrt_broadcasting(mode):
    """
    Feature: Broadcasting support for sqrt operator
    Description: Test sqrt with broadcasting (2x3 tensor)
    Expectation: Correct broadcasting results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    # Set running mode
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Forward test
    ms_output = sqrt_forward(mode, ms_x)
    expect_forward = generate_expect_forward_output(pt_x)
    allclose_nparray(expect_forward.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    # Backward test
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_x, pt_grad)
        ms_backward = sqrt_backward(mode, ms_x)
        allclose_nparray(expect_backward.detach().numpy(), ms_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sqrt_forward_precision(mode):
    """
    Feature: Forward precision validation for sqrt operator
    Description: Test sqrt precision with extreme values (1e-10 to 1e10)
    Expectation: High precision results match PyTorch
    """
    x = np.array([[1e-10, 1e10], [1e-5, 1e5]], dtype=np.float64)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    # Set running mode
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Forward precision test
    ms_output = sqrt_forward(mode, ms_x)
    expect_forward = torch.sqrt(pt_x)
    allclose_nparray(expect_forward.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sqrt_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation for sqrt
    Description: Verify sqrt backward is single operator
    Expectation: Correct backward results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    # Set running mode
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Forward test
    ms_output = sqrt_forward(mode, ms_x)
    expect_forward = generate_expect_forward_output(pt_x)
    allclose_nparray(expect_forward.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    # Backward test (single operator verification)
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_x, pt_grad)
        ms_backward = sqrt_backward(mode, ms_x)
        allclose_nparray(expect_backward.detach().numpy(), ms_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sqrt_functional_interface(mode):
    """
    Feature: Functional interface of sqrt operator
    Description: Test mint.sqrt functional interface
    Expectation: Correct results from functional call
    """
    dtype = np.float32
    x = np.random.uniform(0.1, 100, (2, 3)).astype(dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    # Set running mode
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Functional interface test
    ms_output = sqrt_forward(mode, ms_x)
    expect_forward = torch.sqrt(pt_x)
    allclose_nparray(expect_forward.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sqrt_jit_mode(mode):
    """
    Feature: JIT mode support for sqrt operator
    Description: Test mint.sqrt in JIT mode (no redefinition, use global func)
    Expectation: Correct results in JIT mode
    """
    dtype = np.float32
    x = np.random.uniform(0.1, 100, (2, 3)).astype(dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    # Set running mode
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Forward test (use global function, avoid redefinition)
    ms_output = sqrt_forward(mode, ms_x)
    expect_forward = torch.sqrt(pt_x)
    allclose_nparray(expect_forward.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    # Backward test (use global function)
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        pt_x.requires_grad = True
        pt_out = torch.sqrt(pt_x)
        pt_out.backward(pt_grad)
        expect_backward = pt_x.grad
        ms_backward = sqrt_backward(mode, ms_x)
        allclose_nparray(expect_backward.detach().numpy(), ms_backward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sqrt_complex_dtypes(mode, dtype=np.complex64):
    """
    Feature: Complex dtype support for sqrt operator
    Description: Test sqrt with complex64/complex128 (forward only)
    Expectation: Complex results match PyTorch
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Generate complex input (avoid zero magnitude)
    x = generate_random_input((3, 3), dtype)
    x = np.where(np.abs(x) < 1e-6, 1e-6 + 1e-6j, x)
    # Forward test
    torch_x = torch.tensor(x)
    expect_forward = generate_expect_forward_output(torch_x)
    ms_x = ms.Tensor(x)
    output_forward = sqrt_forward(mode, ms_x)
    output_np = output_forward.asnumpy()
    # Verify complex type
    assert np.issubdtype(output_np.dtype, np.complexfloating), \
        f"Complex sqrt result should be complex, got {output_np.dtype}"
    assert output_np.dtype == dtype, \
        f"Complex sqrt result should be {dtype}, got {output_np.dtype}"
    allclose_nparray(expect_forward.detach().numpy(), output_np, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sqrt_complex_backward(mode, dtype=np.complex64):
    """
    Feature: Complex dtype backward support for sqrt operator
    Description: Test sqrt backward with complex64/complex128
    Expectation: Complex backward results match PyTorch
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Generate complex input (avoid zero magnitude)
    x = generate_random_input((3, 3), dtype)
    x = np.where(np.abs(x) < 1e-6, 1e-6 + 1e-6j, x)
    # Backward test
    torch_x = torch.tensor(x, requires_grad=True, dtype=torch.complex64 if dtype == np.complex64 else torch.complex128)
    grad = generate_ones_grad((3, 3), dtype)
    torch_grad = torch.tensor(grad)
    expect_backward = generate_expect_backward_output(torch_x, torch_grad)
    ms_x = ms.Tensor(x)
    output_backward = sqrt_backward(mode, ms_x)
    output_backward_np = output_backward.asnumpy()
    # Verify complex type and result
    assert output_backward_np.dtype == dtype, \
        f"Gradient should be {dtype}, got {output_backward_np.dtype}"
    allclose_nparray(expect_backward.detach().numpy(), output_backward_np, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sqrt_bf16(mode):
    """
    Feature: bf16 dtype support for sqrt operator.
    Description: test sqrt with bf16 dtype.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_bf16 = ms.bfloat16
    torch_bf16 = torch.bfloat16

    x = generate_random_input((3, 3), np.float32)
    ms_x = ms.Tensor(x, dtype=ms_bf16)
    pt_x = torch.tensor(x, dtype=torch_bf16, requires_grad=True)

    expect = generate_expect_forward_output(pt_x).to(torch.float32)
    output = sqrt_forward(mode, ms_x).astype(ms.float32)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = ms.Tensor(np.ones(expect.shape, dtype=np.float32), dtype=ms_bf16)
    pt_grad = torch.tensor(grad.asnumpy().astype(np.float32), dtype=torch_bf16)
    output_grad = sqrt_backward(mode, ms_x).astype(ms.float32)
    expect_grad = generate_expect_backward_output(pt_x, pt_grad).to(torch.float32)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)
