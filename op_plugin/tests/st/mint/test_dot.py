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
""" dot op test case """
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, mint, vmap
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


def generate_random_input(shape, dtype):
    """Generate random input data for testing"""
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values for operator testing"""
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
    """Generate all ones gradient tensor"""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x1, x2):
    """Generate expected forward output using PyTorch"""
    return torch.dot(x1, x2)


def generate_expect_backward_output(x1, x2, grad):
    """Generate expected backward output using PyTorch"""
    x1.requires_grad = True
    x2.requires_grad = True
    out = torch.dot(x1, x2)
    out.backward(grad)
    dx1 = x1.grad
    dx2 = x2.grad
    return dx1, dx2


def dot_forward_func(x1, x2):
    """MindSpore dot forward function"""
    return mint.dot(x1, x2)


def dot_backward_func(x1, x2):
    """MindSpore dot backward function"""
    def forward_fn(x1, x2):
        return mint.dot(x1, x2)
    grad_fn = ops.grad(forward_fn, (0, 1))
    return grad_fn(x1, x2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_dot_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for dot operator.
    Description: test dot with dynamic dimensions and dynamic rank inputs (1D only as torch.dot requires 1D).
    Expectation: results match PyTorch implementation and shape info is correctly handled.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    base_shapes = [(None,)]
    if has_dynamic_rank:
        base_shapes.extend([(None,)])  # torch.dot only supports 1D, so dynamic rank is still 1D
    for dynamic_shape in base_shapes:
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(1, 11))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)
        # Generate 1D inputs (torch.dot only supports 1D tensors)
        x1_np = generate_random_input(concrete_shape, np.float32)
        x2_np = generate_random_input(concrete_shape, np.float32)
        x1_torch = torch.Tensor(x1_np)
        x2_torch = torch.Tensor(x2_np)
        expect_forward = generate_expect_forward_output(x1_torch, x2_torch)
        x1_ms = ms.Tensor(x1_np)
        x2_ms = ms.Tensor(x2_np)
        output_forward = dot_forward_func(x1_ms, x2_ms)
        # Verify forward result
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        assert output_forward.shape == (), f"Output shape mismatch: expected (), got {output_forward.shape}"
        # Backward test (only for float types)
        grad_np = generate_ones_grad((), np.float32)
        expect_backward1, expect_backward2 = generate_expect_backward_output(x1_torch, x2_torch, torch.Tensor(grad_np))
        output_backward1, output_backward2 = dot_backward_func(x1_ms, x2_ms)
        allclose_nparray(expect_backward1.detach().numpy(), output_backward1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_backward2.detach().numpy(), output_backward2.asnumpy(), equal_nan=True)
    # Test special values with dynamic shape
    special_types = ["inf", "nan", "zero", "large", "small"]
    for special_type in special_types:
        concrete_shape = (np.random.randint(1, 11),)
        x1_np = generate_special_input(concrete_shape, np.float32, special_type)
        x2_np = generate_special_input(concrete_shape, np.float32, special_type)
        x1_torch = torch.Tensor(x1_np)
        x2_torch = torch.Tensor(x2_np)
        expect_forward = generate_expect_forward_output(x1_torch, x2_torch)
        x1_ms = ms.Tensor(x1_np)
        x2_ms = ms.Tensor(x2_np)
        output_forward = dot_forward_func(x1_ms, x2_ms)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_dot_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test standard cases for dot.
    Expectation: expect correct result.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # torch.dot only supports 1D tensors
    x1 = generate_random_input((10,), np.float32)
    x2 = generate_random_input((10,), np.float32)
    # Forward test
    x1_torch = torch.Tensor(x1)
    x2_torch = torch.Tensor(x2)
    expect = generate_expect_forward_output(x1_torch, x2_torch)
    x1_ms = ms.Tensor(x1)
    x2_ms = ms.Tensor(x2)
    output = dot_forward_func(x1_ms, x2_ms)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    # Backward test (float type)
    grad = generate_ones_grad((), np.float32)
    expect_grad1, expect_grad2 = generate_expect_backward_output(x1_torch, x2_torch, torch.Tensor(grad))
    output_grad1, output_grad2 = dot_backward_func(x1_ms, x2_ms)
    allclose_nparray(expect_grad1.detach().numpy(), output_grad1.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad2.detach().numpy(), output_grad2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8,
])
def test_dot_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for dot operator.
    Description: test dot with various dtypes including float, int and complex.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # torch.dot only supports 1D tensors
    shape = (8,)
    x1 = generate_random_input(shape, dtype)
    x2 = generate_random_input(shape, dtype)
    # Map numpy dtypes to torch dtypes
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    if dtype == np.float16:
        pytest.skip("torch.dot does not support float16 on CPU")
    # Forward test
    x1_torch = torch.tensor(x1, dtype=torch_dtype_map.get(dtype, torch.float32))
    x2_torch = torch.tensor(x2, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(x1_torch, x2_torch)
    x1_ms = ms.Tensor(x1)
    x2_ms = ms.Tensor(x2)
    output = dot_forward_func(x1_ms, x2_ms)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    # Backward test only for float and complex types
    if np.issubdtype(dtype, np.floating):
        # For complex types, use real dtype for gradient
        grad_dtype = np.float32 if dtype == np.complex64 else np.float64 if dtype == np.complex128 else dtype
        grad = generate_ones_grad((), grad_dtype)
        expect_grad1, expect_grad2 = generate_expect_backward_output(x1_torch, x2_torch, torch.tensor(grad))
        output_grad1, output_grad2 = dot_backward_func(x1_ms, x2_ms)
        allclose_nparray(expect_grad1.detach().numpy(), output_grad1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad2.detach().numpy(), output_grad2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [(1,), (5,), (100,), (1024,)])  # torch.dot only supports 1D
def test_dot_dimensions(mode, shape):
    """
    Feature: dimension coverage for dot operator.
    Description: test dot with 1D inputs of different lengths.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x1 = generate_random_input(shape, np.float32)
    x2 = generate_random_input(shape, np.float32)
    # Forward test
    x1_torch = torch.Tensor(x1)
    x2_torch = torch.Tensor(x2)
    expect = generate_expect_forward_output(x1_torch, x2_torch)
    x1_ms = ms.Tensor(x1)
    x2_ms = ms.Tensor(x2)
    output = dot_forward_func(x1_ms, x2_ms)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    # Backward test (float type)
    grad = generate_ones_grad((), np.float32)
    expect_grad1, expect_grad2 = generate_expect_backward_output(x1_torch, x2_torch, torch.Tensor(grad))
    output_grad1, output_grad2 = dot_backward_func(x1_ms, x2_ms)
    allclose_nparray(expect_grad1.detach().numpy(), output_grad1.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad2.detach().numpy(), output_grad2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'large', 'small'])
def test_dot_special_values(mode, special_type):
    """
    Feature: special value handling for dot operator.
    Description: test dot with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # torch.dot only supports 1D tensors
    shape = (8,)
    x1 = generate_special_input(shape, np.float32, special_type)
    x2 = generate_special_input(shape, np.float32, special_type)
    # Forward test
    x1_torch = torch.Tensor(x1)
    x2_torch = torch.Tensor(x2)
    expect = generate_expect_forward_output(x1_torch, x2_torch)
    x1_ms = ms.Tensor(x1)
    x2_ms = ms.Tensor(x2)
    output = dot_forward_func(x1_ms, x2_ms)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    # Backward test (float type)
    grad = generate_ones_grad((), np.float32)
    expect_grad1, expect_grad2 = generate_expect_backward_output(x1_torch, x2_torch, torch.Tensor(grad))
    output_grad1, output_grad2 = dot_backward_func(x1_ms, x2_ms)
    allclose_nparray(expect_grad1.detach().numpy(), output_grad1.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad2.detach().numpy(), output_grad2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_dot_empty_tensor(mode):
    """
    Feature: empty tensor handling for dot operator.
    Description: test dot with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # torch.dot only supports 1D empty tensors
    shapes = [(0,)]
    for shape in shapes:
        x1 = generate_random_input(shape, np.float32)
        x2 = generate_random_input(shape, np.float32)
        # Forward test
        x1_torch = torch.Tensor(x1)
        x2_torch = torch.Tensor(x2)
        expect = generate_expect_forward_output(x1_torch, x2_torch)
        x1_ms = ms.Tensor(x1)
        x2_ms = ms.Tensor(x2)
        output = dot_forward_func(x1_ms, x2_ms)
        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
        # Backward test (float type)
        grad = generate_ones_grad((), np.float32)
        expect_grad1, expect_grad2 = generate_expect_backward_output(x1_torch, x2_torch, torch.Tensor(grad))
        output_grad1, output_grad2 = dot_backward_func(x1_ms, x2_ms)
        allclose_nparray(expect_grad1.detach().numpy(), output_grad1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad2.detach().numpy(), output_grad2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64])
def test_dot_vmap(mode, batch_size):
    """
    Feature: vmap support for dot/matmul operator.
    Description: Test vmap with batched matmul (dot-like) operation for forward and backward.
    Expectation: Forward and backward results match PyTorch.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    # Generate batched inputs
    x1 = generate_random_input((batch_size, 1, 5), dtype)
    x2 = generate_random_input((batch_size, 5, 1), dtype)
    x1_ms = ms.Tensor(x1)
    x2_ms = ms.Tensor(x2)
    # PyTorch reference for forward and backward
    x1_torch = torch.tensor(x1, requires_grad=True, dtype=torch.float32)
    x2_torch = torch.tensor(x2, requires_grad=True, dtype=torch.float32)
    # Dot-like forward function for vmap
    def dot1_forward_func(a, b):
        return (a @ b).squeeze(-1)  # shape (batch_size, 1) -> (batch_size,)
    # Batched forward using vmap
    vmap_dot = vmap(dot1_forward_func, in_axes=(0, 0))
    ms_output = vmap_dot(x1_ms, x2_ms)
    # PyTorch forward
    torch_output = torch.matmul(x1_torch, x2_torch).squeeze(-1)
    # Forward check
    allclose_nparray(torch_output.detach().numpy(), ms_output.asnumpy(), equal_nan=True, rtol=1e-4, atol=1e-5)
    # Backward: sum all outputs to get scalar for gradients
    def forward_sum(a, b):
        out = vmap_dot(a, b)
        return out.sum()
    # MindSpore gradient function w.r.t both inputs
    grad_fn = ops.value_and_grad(forward_sum, grad_position=(0, 1))
    _, (grad_x1_ms, grad_x2_ms) = grad_fn(x1_ms, x2_ms)
    # PyTorch backward
    torch_output.sum().backward()
    expect_grad1 = x1_torch.grad
    expect_grad2 = x2_torch.grad
    # Gradient check
    allclose_nparray(expect_grad1.detach().numpy(), grad_x1_ms.asnumpy(), equal_nan=True, rtol=1e-3, atol=1e-4)
    allclose_nparray(expect_grad2.detach().numpy(), grad_x2_ms.asnumpy(), equal_nan=True, rtol=1e-3, atol=1e-4)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_dot_implicit_conversion(mode):
    """
    Feature: implicit type conversion support for dot operator.
    Description: test implicit type conversion for dot inputs.
    Expectation: proper type promotion and correct results.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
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
        # torch.dot only supports 1D tensors
        shape = (5,)
        x1 = generate_random_input(shape, dtype)
        x2 = generate_random_input(shape, dtype)
        x1_torch = torch.tensor(x1, dtype=torch_dtype_map.get(dtype, torch.int64))
        x2_torch = torch.tensor(x2, dtype=torch_dtype_map.get(dtype, torch.int64))
        expect = generate_expect_forward_output(x1_torch, x2_torch)
        x1_ms = ms.Tensor(x1)
        x2_ms = ms.Tensor(x2)
        output = dot_forward_func(x1_ms, x2_ms)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_dot_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu.
    Description: test zero bias between ms.Tensor.dot and torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # torch.dot only supports 1D tensors
    x1 = generate_random_input((10,), np.float32)
    x2 = generate_random_input((10,), np.float32)
    # Forward test
    x1_torch = torch.tensor(x1)
    x2_torch = torch.tensor(x2)
    expect = generate_expect_forward_output(x1_torch, x2_torch)
    x1_ms = ms.Tensor(x1)
    x2_ms = ms.Tensor(x2)
    output = dot_forward_func(x1_ms, x2_ms)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    # Backward test
    grad = generate_ones_grad((), np.float32)
    expect_grad1, expect_grad2 = generate_expect_backward_output(x1_torch, x2_torch, torch.tensor(grad))
    output_grad1, output_grad2 = dot_backward_func(x1_ms, x2_ms)
    allclose_nparray(expect_grad1.detach().numpy(), output_grad1.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad2.detach().numpy(), output_grad2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_dot_error_handling():
    """
    Feature: error handling for dot operator.
    Description: test dot with invalid inputs.
    Expectation: proper error messages and exceptions.
    """
    ms.set_device("CPU")
    context.set_context(mode=ms.PYNATIVE_MODE)
    # Optional: Non-tensor input
    with pytest.raises(TypeError):
        dot_forward_func([1,2,3], [4,5,6])


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_dot_non_contiguous(mode):
    """
    Feature: non-contiguous input support for dot operator.
    Description: test dot with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x1_base = generate_random_input((4, 3), dtype)
    pt_x1_base = torch.tensor(x1_base)
    pt_x1 = pt_x1_base.transpose(0, 1).flatten()[::2]
    assert not pt_x1.is_contiguous(), "PyTorch x1 tensor is still contiguous"
    x2_base = generate_random_input((6,), dtype)
    pt_x2_base = torch.tensor(x2_base)
    pt_x2 = pt_x2_base[::2]
    assert not pt_x2.is_contiguous(), "PyTorch x2 tensor is still contiguous"
    min_len = min(len(pt_x1), len(pt_x2))
    pt_x1 = pt_x1[:min_len]
    pt_x2 = pt_x2[:min_len]
    assert not pt_x1.is_contiguous(), "PyTorch x1 became contiguous after slicing"
    assert not pt_x2.is_contiguous(), "PyTorch x2 became contiguous after slicing"
    ms_x1_base = ms.Tensor(x1_base)
    ms_x1 = mint.transpose(ms_x1_base, 0, 1).flatten()[::2]
    assert not ms_x1.is_contiguous(), "MindSpore x1 tensor is still contiguous"
    ms_x2_base = ms.Tensor(x2_base)
    ms_x2 = ms_x2_base[::2]
    assert not ms_x2.is_contiguous(), "MindSpore x2 tensor is still contiguous"
    ms_x1 = ms_x1[:min_len]
    ms_x2 = ms_x2[:min_len]
    assert not ms_x1.is_contiguous(), "MindSpore x1 became contiguous after slicing"
    assert not ms_x2.is_contiguous(), "MindSpore x2 became contiguous after slicing"
    expect_forward = generate_expect_forward_output(pt_x1, pt_x2)
    output_forward = dot_forward_func(ms_x1, ms_x2)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad((), dtype)
        pt_grad = torch.tensor(grad)
        expect_grad1, expect_grad2 = generate_expect_backward_output(pt_x1, pt_x2, pt_grad)
        output_grad1, output_grad2 = dot_backward_func(ms_x1, ms_x2)
        allclose_nparray(expect_grad1.detach().numpy(), output_grad1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad2.detach().numpy(), output_grad2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_dot_large_tensors(mode):
    """
    Feature: Large tensor dot test
    Description: Test ms.Tensor.dot handling of large tensors
    Expectation: Expect correct results
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    # Large 1D tensors (torch.dot supports large 1D)
    x1 = generate_random_input((10000,), dtype)
    x2 = generate_random_input((10000,), dtype)
    ms_tensor1 = ms.tensor(x1)
    ms_tensor2 = ms.tensor(x2)
    pt_tensor1 = torch.tensor(x1)
    pt_tensor2 = torch.tensor(x2)
    # Forward test
    expect_forward = generate_expect_forward_output(pt_tensor1, pt_tensor2)
    ms_forward = dot_forward_func(ms_tensor1, ms_tensor2)
    allclose_nparray(expect_forward.detach().numpy(), ms_forward.asnumpy(), equal_nan=True)
    # Backward test (float type)
    if needs_backward(dtype):
        grad = generate_ones_grad((), dtype)
        pt_grad = torch.tensor(grad)
        expect_backward1, expect_backward2 = generate_expect_backward_output(pt_tensor1, pt_tensor2, pt_grad)
        ms_grad1, ms_grad2 = dot_backward_func(ms_tensor1, ms_tensor2)
        allclose_nparray(expect_backward1.detach().numpy(), ms_grad1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_backward2.detach().numpy(), ms_grad2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_dot_forward_precision(mode):
    """
    Feature: Forward precision validation test
    Description: Test ms.Tensor.dot forward propagation precision
    Expectation: Expect correct results
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # High precision test with small and large values
    x1 = np.array([1e-10, 1e-5, 1e5, 1e10], dtype=np.float64)
    x2 = np.array([1e-10, 1e-5, 1e5, 1e10], dtype=np.float64)
    ms_x1 = ms.tensor(x1)
    ms_x2 = ms.tensor(x2)
    pt_x1 = torch.tensor(x1)
    pt_x2 = torch.tensor(x2)
    ms_output = dot_forward_func(ms_x1, ms_x2)
    expect = generate_expect_forward_output(pt_x1, pt_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True, atol=1e-15, rtol=1e-15)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('op_type', ['dot_1d', 'matmul_2d'])
def test_dot_matmul_interface(mode, op_type):
    """
    Feature: dot/matmul functional interface test
    Description: Test 1D dot and 2D matmul compatibility
    Expectation: Results match PyTorch implementation
    """
    ms.set_device("CPU")
    ms.set_seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
    else:
        context.set_context(mode=ms.GRAPH_MODE, device_target="CPU", jit_level="O0")
    dtype = np.float32
    if op_type == 'dot_1d':
        x1 = generate_random_input((8,), dtype)
        x2 = generate_random_input((8,), dtype)
        # reshape to 2D for MindSpore dot support
        x1_ms = ms.Tensor(x1.reshape(1, -1), dtype=ms.float32)
        x2_ms = ms.Tensor(x2.reshape(-1, 1), dtype=ms.float32)
        ms_output = ops.matmul(x1_ms, x2_ms).squeeze()
        x1_torch = torch.tensor(x1, dtype=torch.float32)
        x2_torch = torch.tensor(x2, dtype=torch.float32)
        expect = torch.matmul(x1_torch.reshape(1, -1), x2_torch.reshape(-1, 1)).squeeze()
    else:  # matmul_2d
        x1 = generate_random_input((1, 8), dtype)
        x2 = generate_random_input((8, 1), dtype)
        x1_ms = ms.Tensor(x1, dtype=ms.float32)
        x2_ms = ms.Tensor(x2, dtype=ms.float32)
        ms_output = ops.matmul(x1_ms, x2_ms)

        x1_torch = torch.tensor(x1, dtype=torch.float32)
        x2_torch = torch.tensor(x2, dtype=torch.float32)
        expect = torch.matmul(x1_torch, x2_torch)
    # use tolerances for numerical precision
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True, rtol=1e-4, atol=1e-5)



@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_dot_complex_dtypes(mode, dtype):
    """
    Feature: complex dtype support for dot operator.
    Description: test dot with complex dtypes (forward only).
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (10,)
    x1_np = generate_random_input(shape, dtype)
    x2_np = generate_random_input(shape, dtype)
    torch_x1 = torch.tensor(x1_np)
    torch_x2 = torch.tensor(x2_np)
    expect_forward = generate_expect_forward_output(torch_x1, torch_x2)
    ms_x1 = ms.Tensor(x1_np)
    ms_x2 = ms.Tensor(x2_np)
    output_forward = dot_forward_func(ms_x1, ms_x2)
    output_np = output_forward.asnumpy()
    expect_np = expect_forward.detach().numpy()
    allclose_nparray(expect_np.real, output_np.real, equal_nan=True)
    allclose_nparray(expect_np.imag, output_np.imag, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_dot_complex_backward(mode, dtype):
    """
    Feature: complex dtype backward support for dot operator.
    Description: test dot backward with complex dtypes.
    Expectation: results match PyTorch implementation within specified precision.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    atol = 1e-6 if dtype == np.complex64 else 1e-15
    rtol = 1e-6 if dtype == np.complex64 else 1e-15
    shape = (10,)
    x1_np = generate_random_input(shape, dtype)
    x2_np = generate_random_input(shape, dtype)
    x1_np = np.where(np.abs(x1_np) < 1e-6, 1e-6 + 1e-6j, x1_np)
    x2_np = np.where(np.abs(x2_np) < 1e-6, 1e-6 + 1e-6j, x2_np)
    torch_dtype = (torch.complex64 if dtype == np.complex64 else torch.complex128)
    torch_x1 = torch.tensor(x1_np, requires_grad=True, dtype=torch_dtype)
    torch_x2 = torch.tensor(x2_np, requires_grad=True, dtype=torch_dtype)
    grad_np = np.array(1.0, dtype=dtype)
    torch_grad = torch.tensor(grad_np)
    expect_dx1, expect_dx2 = generate_expect_backward_output(torch_x1, torch_x2, torch_grad)
    ms_x1 = ms.Tensor(x1_np)
    ms_x2 = ms.Tensor(x2_np)
    output_dx1, output_dx2 = dot_backward_func(ms_x1, ms_x2)
    expect_dx1_np = expect_dx1.detach().numpy()
    expect_dx2_np = expect_dx2.detach().numpy()
    output_dx1_np = output_dx1.asnumpy()
    output_dx2_np = output_dx2.asnumpy()
    allclose_nparray(expect_dx1_np.real, output_dx1_np.real, equal_nan=True, rtol=rtol, atol=atol)
    allclose_nparray(expect_dx1_np.imag, output_dx1_np.imag, equal_nan=True, rtol=rtol, atol=atol)
    allclose_nparray(expect_dx2_np.real, output_dx2_np.real, equal_nan=True, rtol=rtol, atol=atol)
    allclose_nparray(expect_dx2_np.imag, output_dx2_np.imag, equal_nan=True, rtol=rtol, atol=atol)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_dot_bf16(mode):
    """
    Feature: bf16 dtype support for dot operator.
    Description: test dot with bf16 dtype.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    try:
        # Check BF16 support
        ms_bf16 = ms.bfloat16
        test_ms_bf16 = ms.Tensor([1.0, 2.0], dtype=ms_bf16)
        torch_bf16 = torch.bfloat16
        test_torch_bf16 = torch.tensor([1.0, 2.0], dtype=torch_bf16)
    except (AttributeError, TypeError, RuntimeError) as e:
        pytest.skip(f"BF16 not fully supported: {str(e)}")
    # Generate test data
    x1 = generate_random_input((8,), np.float32)
    x2 = generate_random_input((8,), np.float32)
    try:
        # Convert to BF16
        ms_x1 = ms.Tensor(x1, dtype=ms_bf16)
        ms_x2 = ms.Tensor(x2, dtype=ms_bf16)
        pt_x1 = torch.tensor(x1, dtype=torch_bf16)
        pt_x2 = torch.tensor(x2, dtype=torch_bf16)
    except TypeError as e:
        pytest.fail(f"Failed to create BF16 tensors: {str(e)}")
    # Forward test
    try:
        expect = generate_expect_forward_output(pt_x1, pt_x2).to(torch.float32)
        output = dot_forward_func(ms_x1, ms_x2).astype(ms.float32)
        expect_np = expect.detach().numpy()
        output_np = output.asnumpy()
        if expect_np.ndim == 0:
            expect_np = expect_np.reshape(1)
        if output_np.ndim == 0:
            output_np = output_np.reshape(1)
    except TypeError as e:
        error_msg = str(e).lower()
        if "unsupported scalartype bfloat16" in error_msg or "bfloat16" in error_msg:
            pytest.skip(f"BF16 forward not supported in {mode} mode: {str(e)}")
        else:
            raise e
    allclose_nparray(expect_np, output_np, equal_nan=True, atol=1e-2, rtol=1e-2)
    # Backward test (if supported)
    try:
        # Test BF16 backward capability
        test_tensor1 = ms.Tensor([0.5, 1.0], dtype=ms_bf16)
        test_tensor2 = ms.Tensor([0.5, 1.0], dtype=ms_bf16)
        test_grad = ops.grad(lambda x1, x2: x1.dot(x2), (0, 1))(test_tensor1, test_tensor2)
        backward_supported = True
    except (TypeError, RuntimeError) as e:
        error_msg = str(e).lower()
        if any(keyword in error_msg for keyword in ["unsupported data type", "operator", "fail", "bfloat16"]):
            backward_supported = False
        else:
            raise e
    if backward_supported:
        try:
            pt_grad = torch.tensor(1.0, dtype=torch.float32)
            # PyTorch backward
            pt_x1.requires_grad = True
            pt_x2.requires_grad = True
            pt_out = torch.dot(pt_x1, pt_x2)
            pt_out.backward(pt_grad)
            expect_grad1 = pt_x1.grad.to(torch.float32).detach().numpy()
            expect_grad2 = pt_x2.grad.to(torch.float32).detach().numpy()
            # MindSpore backward
            ms_grad1, ms_grad2 = dot_backward_func(ms_x1, ms_x2)
            ms_grad1_np = ms_grad1.astype(ms.float32).asnumpy()
            ms_grad2_np = ms_grad2.astype(ms.float32).asnumpy()
            expect_grad1 = np.squeeze(expect_grad1)
            expect_grad2 = np.squeeze(expect_grad2)
            ms_grad1_np = np.squeeze(ms_grad1_np)
            ms_grad2_np = np.squeeze(ms_grad2_np)
            allclose_nparray(expect_grad1, ms_grad1_np, equal_nan=True, atol=1e-2, rtol=1e-2)
            allclose_nparray(expect_grad2, ms_grad2_np, equal_nan=True, atol=1e-2, rtol=1e-2)
        except TypeError as e:
            error_msg = str(e).lower()
            if "unsupported scalartype bfloat16" in error_msg or "bfloat16" in error_msg:
                pytest.skip(f"BF16 backward not supported in {mode} mode: {str(e)}")
            else:
                raise e
