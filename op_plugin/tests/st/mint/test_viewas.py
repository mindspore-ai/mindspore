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

"""view_as op test case"""
# pylint: disable=unused-variable
import torch
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, jit, vmap
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


def generate_random_input(shape, dtype):
    """Generate test data."""
    if np.issubdtype(dtype, np.complexfloating):
        # For complex types, generate real and imaginary parts
        real_part = np.random.uniform(-10, 10, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-10, 10, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        # For integer types
        return np.random.randint(-100, 100, shape).astype(dtype)
    if np.issubdtype(dtype, np.bool_):
        # For boolean type
        return np.random.choice([True, False], shape).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, other):
    """Generate test data."""
    return x.view_as(other)


def generate_expect_backward_output(x, other, grad):
    """Generate test data."""
    x.requires_grad = True
    out = x.view_as(other)
    out.backward(grad)
    dx = x.grad
    return dx


def viewas_forward_func(x, other):
    """MindSpore forward function wrapper."""
    return x.view_as(other)


def viewas_backward_func(x, other):
    """MindSpore backward (grad) function wrapper."""
    def forward_fn(x):
        return x.view_as(other).sum()
    return ops.grad(forward_fn, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_viewas_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function view_as.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_random_input((6, 4), np.float32)

    torch_x = torch.Tensor(x)
    torch_other = torch.Tensor(other)
    expect = generate_expect_forward_output(torch_x, torch_other)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch_other, torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = viewas_forward_func(ms_x, ms_other)
        output_grad = viewas_backward_func(ms_x, ms_other)
    else:
        output = (jit(viewas_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_other)
        output_grad = (jit(viewas_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.bool_
])
def test_viewas_different_dtypes(mode, dtype):
    """
    Feature: ViewAs test with different data types
    Description: Test Tensor.view_as handling of different data types
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3, 4), dtype)
    other = generate_random_input((6, 4), dtype)

    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.bool_: torch.bool,
    }

    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    torch_other = torch.tensor(
        other, dtype=torch_dtype_map.get(
            dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x, torch_other)

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = viewas_forward_func(ms_x, ms_other)
    else:
        output = (jit(viewas_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for types that support gradient computation
    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, torch_other, torch.tensor(grad))
        output_grad = viewas_backward_func(ms_x, ms_other)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_viewas_complex_dtypes(mode, dtype):
    """
    Feature: ViewAs test with complex data types
    Description: Test Tensor.view_as handling of complex data types
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3, 4), dtype)
    other = generate_random_input((6, 4), dtype)

    torch_dtype_map = {
        np.complex64: torch.complex64,
        np.complex128: torch.complex128,
    }

    torch_x = torch.tensor(
        x, dtype=torch_dtype_map.get(
            dtype, torch.complex64))
    torch_other = torch.tensor(
        other, dtype=torch_dtype_map.get(
            dtype, torch.complex64))
    expect = generate_expect_forward_output(torch_x, torch_other)

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = viewas_forward_func(ms_x, ms_other)
    else:
        output = (jit(viewas_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, torch_other, torch.tensor(grad))
        output_grad = viewas_backward_func(ms_x, ms_other)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('input_shape,other_shape', [
    ((12,), (3, 4)),           # 1D -> 2D
    ((2, 6), (3, 4)),          # 2D -> 2D reshape
    ((2, 3, 4), (6, 4)),       # 3D -> 2D
    ((24,), (2, 3, 4)),        # 1D -> 3D
    ((2, 3, 4), (2, 12)),      # 3D -> 2D different shape
    ((2, 2, 3, 2), (4, 6)),    # 4D -> 2D
    ((24,), (2, 2, 2, 3)),     # 1D -> 4D
    ((4, 6), (2, 2, 3, 2)),    # 2D -> 4D
])
def test_viewas_dimensions(mode, input_shape, other_shape):
    """
    Feature: dimension coverage for view_as operator.
    Description: test view_as with various dimension combinations.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input(input_shape, np.float32)
    other = generate_random_input(other_shape, np.float32)

    torch_x = torch.Tensor(x)
    torch_other = torch.Tensor(other)
    expect = generate_expect_forward_output(torch_x, torch_other)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch_other, torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = viewas_forward_func(ms_x, ms_other)
        output_grad = viewas_backward_func(ms_x, ms_other)
    else:
        output = (jit(viewas_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_other)
        output_grad = (jit(viewas_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_viewas_empty_tensor(mode):
    """
    Feature: Empty tensor view_as test
    Description: Test Tensor.view_as handling of empty tensors
    Expectation: Expect correct results
    """
    test_cases = [
        ((0,), (0,)),
        ((2, 0), (0,)),
        ((0, 3, 4), (0, 12)),
    ]

    for input_shape, other_shape in test_cases:
        x = generate_random_input(input_shape, np.float32)
        other = generate_random_input(other_shape, np.float32)

        torch_x = torch.Tensor(x)
        torch_other = torch.Tensor(other)
        expect = generate_expect_forward_output(torch_x, torch_other)

        ms_x = ms.Tensor(x)
        ms_other = ms.Tensor(other)

        if mode == 'pynative':
            context.set_context(mode=ms.PYNATIVE_MODE)
            output = viewas_forward_func(ms_x, ms_other)
        else:
            output = (jit(viewas_forward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms_x, ms_other)

        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)

        # Test backward for empty tensors
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch.Tensor(x), torch_other, torch.Tensor(grad))
        output_grad = viewas_backward_func(ms_x, ms_other)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_viewas_vmap(mode, batch_size):
    """
    Feature: vmap support for view_as operator.
    Description: test view_as with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input((batch_size, 12), np.float32)
    other = generate_random_input((batch_size, 3, 4), np.float32)

    torch_x = torch.tensor(x)
    torch_other = torch.tensor(other)
    expect = torch.stack([torch_x[i].view_as(torch_other[i])
                         for i in range(batch_size)])

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        vmap_viewas = vmap(viewas_forward_func, in_axes=(0, 0))
        output = vmap_viewas(ms_x, ms_other)
    else:
        vmap_viewas = vmap(viewas_forward_func, in_axes=(0, 0))
        output = (jit(vmap_viewas,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for vmap
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, torch_other, torch.tensor(grad))

    def forward_fn(x, other):
        return vmap(viewas_forward_func, in_axes=(0, 0))(x, other).sum()

    def vmap_viewas_grad(x, other):
        return ops.grad(forward_fn, (0,))(x, other)

    output_grad = vmap_viewas_grad(ms_x, ms_other)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_viewas_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test Tensor.view_as method interface
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_random_input((6, 4), np.float32)

    torch_x = torch.tensor(x)
    torch_other = torch.tensor(other)
    expect = generate_expect_forward_output(torch_x, torch_other)

    ms_x = ms.tensor(x)
    ms_other = ms.tensor(other)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        ms_output = viewas_forward_func(ms_x, ms_other)
    else:
        ms_output = (jit(viewas_forward_func,
                         backend="ms_backend",
                         jit_level="O0"))(ms_x, ms_other)

    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_viewas_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between Tensor.view_as and torch_cpu computation results
    Expectation: Expect complete consistency with torch_cpu results
    """
    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_random_input((6, 4), np.float32)

    torch_x = torch.tensor(x)
    torch_other = torch.tensor(other)
    expect = generate_expect_forward_output(torch_x, torch_other)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch_other, torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = viewas_forward_func(ms_x, ms_other)
        output_grad = viewas_backward_func(ms_x, ms_other)
    else:
        output = (jit(viewas_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_other)
        output_grad = (jit(viewas_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_viewas_large_tensors(mode):
    """
    Feature: Large tensor view_as test
    Description: Test Tensor.view_as handling of large tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((100, 50), dtype)
    other = generate_random_input((50, 100), dtype)

    ms_tensor = ms.tensor(x)
    ms_other = ms.tensor(other)
    pt_tensor = torch.tensor(x)
    pt_other = torch.tensor(other)

    expect_forward = generate_expect_forward_output(pt_tensor, pt_other)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        ms_forward = viewas_forward_func(ms_tensor, ms_other)
    else:
        ms_forward = (jit(viewas_forward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms_tensor, ms_other)

    allclose_nparray(
        expect_forward.detach().numpy(),
        ms_forward.asnumpy(),
        equal_nan=True)

    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(
            pt_tensor, pt_other, pt_grad)
        ms_grad = viewas_backward_func(ms_tensor, ms_other)
        allclose_nparray(
            expect_backward.detach().numpy(),
            ms_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_viewas_special_values(mode):
    """
    Feature: special value handling for view_as operator.
    Description: test view_as with inf and nan values.
    Expectation: results match PyTorch implementation.
    """
    # Test with inf values
    x_inf = np.array([[1.0, np.inf], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    other_inf = np.zeros((6,), dtype=np.float32)

    torch_x = torch.Tensor(x_inf)
    torch_other = torch.Tensor(other_inf)
    expect = generate_expect_forward_output(torch_x, torch_other)

    ms_x = ms.Tensor(x_inf)
    ms_other = ms.Tensor(other_inf)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = viewas_forward_func(ms_x, ms_other)
    else:
        output = (jit(viewas_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for inf values
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x_inf), torch_other, torch.Tensor(grad))
    output_grad = viewas_backward_func(ms_x, ms_other)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)

    # Test with nan values
    x_nan = np.array([[1.0, np.nan], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    other_nan = np.zeros((6,), dtype=np.float32)

    torch_x = torch.Tensor(x_nan)
    torch_other = torch.Tensor(other_nan)
    expect = generate_expect_forward_output(torch_x, torch_other)

    ms_x = ms.Tensor(x_nan)
    ms_other = ms.Tensor(other_nan)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = viewas_forward_func(ms_x, ms_other)
    else:
        output = (jit(viewas_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for nan values
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x_nan), torch_other, torch.Tensor(grad))
    output_grad = viewas_backward_func(ms_x, ms_other)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_viewas_identity_shape(mode):
    """
    Feature: Identity shape test
    Description: Test view_as when other has the same shape as input
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_random_input((2, 3, 4), np.float32)

    torch_x = torch.Tensor(x)
    torch_other = torch.Tensor(other)
    expect = generate_expect_forward_output(torch_x, torch_other)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch_other, torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = viewas_forward_func(ms_x, ms_other)
        output_grad = viewas_backward_func(ms_x, ms_other)
    else:
        output = (jit(viewas_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_other)
        output_grad = (jit(viewas_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_viewas_flatten_unflatten(mode):
    """
    Feature: Flatten and unflatten test
    Description: Test view_as for flattening and unflattening operations
    Expectation: Expect correct results
    """
    # Test flatten: multi-dim -> 1D
    x_flatten = generate_random_input((2, 3, 4), np.float32)
    other_flatten = generate_random_input((24,), np.float32)

    torch_x = torch.Tensor(x_flatten)
    torch_other = torch.Tensor(other_flatten)
    expect = generate_expect_forward_output(torch_x, torch_other)

    ms_x = ms.Tensor(x_flatten)
    ms_other = ms.Tensor(other_flatten)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = viewas_forward_func(ms_x, ms_other)
    else:
        output = (jit(viewas_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for flatten
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x_flatten), torch_other, torch.Tensor(grad))
    output_grad = viewas_backward_func(ms_x, ms_other)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)

    # Test unflatten: 1D -> multi-dim
    x_unflatten = generate_random_input((24,), np.float32)
    other_unflatten = generate_random_input((2, 3, 4), np.float32)

    torch_x = torch.Tensor(x_unflatten)
    torch_other = torch.Tensor(other_unflatten)
    expect = generate_expect_forward_output(torch_x, torch_other)

    ms_x = ms.Tensor(x_unflatten)
    ms_other = ms.Tensor(other_unflatten)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = viewas_forward_func(ms_x, ms_other)
    else:
        output = (jit(viewas_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for unflatten
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x_unflatten), torch_other, torch.Tensor(grad))
    output_grad = viewas_backward_func(ms_x, ms_other)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_viewas_negative_one_inference(mode):
    """
    Feature: Shape inference with -1 dimension test
    Description: Test view_as with shapes that would typically use -1 for inference
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3, 4), np.float32)
    # Shape (8, 3) has same total elements as (2, 3, 4) = 24
    other = generate_random_input((8, 3), np.float32)

    torch_x = torch.Tensor(x)
    torch_other = torch.Tensor(other)
    expect = generate_expect_forward_output(torch_x, torch_other)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch_other, torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = viewas_forward_func(ms_x, ms_other)
        output_grad = viewas_backward_func(ms_x, ms_other)
    else:
        output = (jit(viewas_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_other)
        output_grad = (jit(viewas_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_viewas_scalar_tensor(mode):
    """
    Feature: Scalar tensor test
    Description: Test view_as with scalar tensors (0D tensors)
    Expectation: Expect correct results
    """
    x = generate_random_input((), np.float32)
    other = generate_random_input((), np.float32)

    torch_x = torch.tensor(x)
    torch_other = torch.tensor(other)
    expect = generate_expect_forward_output(torch_x, torch_other)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.tensor(x), torch_other, torch.tensor(grad))

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = viewas_forward_func(ms_x, ms_other)
        output_grad = viewas_backward_func(ms_x, ms_other)
    else:
        output = (jit(viewas_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_other)
        output_grad = (jit(viewas_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_viewas_repeated_operations(mode):
    """
    Feature: Repeated operations test
    Description: Test view_as with multiple repeated calls
    Expectation: Each call produces correct result
    """
    x = generate_random_input((24,), np.float32)
    other1 = generate_random_input((2, 3, 4), np.float32)
    other2 = generate_random_input((6, 4), np.float32)
    other3 = generate_random_input((24,), np.float32)

    torch_x = torch.Tensor(x)
    torch_other1 = torch.Tensor(other1)
    torch_other2 = torch.Tensor(other2)
    torch_other3 = torch.Tensor(other3)

    ms_x = ms.Tensor(x)
    ms_other1 = ms.Tensor(other1)
    ms_other2 = ms.Tensor(other2)
    ms_other3 = ms.Tensor(other3)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output1 = viewas_forward_func(ms_x, ms_other1)
        output2 = viewas_forward_func(output1, ms_other2)
        output3 = viewas_forward_func(output2, ms_other3)
    else:
        jit_func = jit(
            viewas_forward_func,
            backend="ms_backend",
            jit_level="O0")
        output1 = jit_func(ms_x, ms_other1)
        output2 = jit_func(output1, ms_other2)
        output3 = jit_func(output2, ms_other3)

    expect1 = torch_x.view_as(torch_other1)
    expect2 = expect1.view_as(torch_other2)
    expect3 = expect2.view_as(torch_other3)

    allclose_nparray(
        expect1.detach().numpy(),
        output1.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect2.detach().numpy(),
        output2.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect3.detach().numpy(),
        output3.asnumpy(),
        equal_nan=True)
