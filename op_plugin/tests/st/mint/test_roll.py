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

"""roll op test case"""
# pylint: disable=unused-variable
import torch
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap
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


def generate_expect_forward_output(x, shifts, dims=None):
    """Generate test data."""
    if dims is None:
        return torch.roll(x, shifts)
    return torch.roll(x, shifts, dims)


def generate_expect_backward_output(x, shifts, dims, grad):
    """Generate test data."""
    x.requires_grad = True
    if dims is None:
        out = torch.roll(x, shifts)
    else:
        out = torch.roll(x, shifts, dims)
    out.backward(grad)
    dx = x.grad
    return dx


def roll_forward_func(x, shifts, dims=None):
    """MindSpore forward function wrapper."""
    if dims is None:
        return mint.roll(x, shifts)
    return mint.roll(x, shifts, dims)


def roll_backward_func(x, shifts, dims=None):
    """MindSpore backward (grad) function wrapper."""
    def forward_fn(x):
        if dims is None:
            return mint.roll(x, shifts).sum()
        return mint.roll(x, shifts, dims).sum()
    return ops.grad(forward_fn, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_roll_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function roll.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    shifts = 2
    dims = 1

    torch_x = torch.Tensor(x)
    expect = generate_expect_forward_output(torch_x, shifts, dims)

    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), shifts, dims, torch.Tensor(grad))

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = roll_forward_func(ms_x, shifts, dims)
        output_grad = roll_backward_func(ms_x, shifts, dims)
    else:
        output = (jit(roll_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, shifts, dims)
        output_grad = (jit(roll_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, shifts, dims)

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
def test_roll_different_dtypes(mode, dtype):
    """
    Feature: Roll test with different data types
    Description: Test mint.roll handling of different data types
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3, 4), dtype)
    shifts = 1
    dims = 0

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
    expect = generate_expect_forward_output(torch_x, shifts, dims)

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = roll_forward_func(ms_x, shifts, dims)
    else:
        output = (jit(roll_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, shifts, dims)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for types that support gradient computation
    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, shifts, dims, torch.tensor(grad))

        if mode == 'pynative':
            output_grad = roll_backward_func(ms_x, shifts, dims)
        else:
            output_grad = (jit(roll_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x, shifts, dims)

        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_roll_complex_dtypes(mode, dtype):
    """
    Feature: Roll test with complex data types
    Description: Test mint.roll handling of complex data types
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3, 4), dtype)
    shifts = 1
    dims = 1

    torch_dtype_map = {
        np.complex64: torch.complex64,
        np.complex128: torch.complex128,
    }

    torch_x = torch.tensor(
        x, dtype=torch_dtype_map.get(
            dtype, torch.complex64))
    expect = generate_expect_forward_output(torch_x, shifts, dims)

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = roll_forward_func(ms_x, shifts, dims)
    else:
        output = (jit(roll_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, shifts, dims)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, shifts, dims, torch.tensor(grad))

        if mode == 'pynative':
            output_grad = roll_backward_func(ms_x, shifts, dims)
        else:
            output_grad = (jit(roll_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x, shifts, dims)

        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),  # 0D
    (1,),  # 1D
    (5,),
    (3, 4),  # 2D
    (2, 3, 4),  # 3D
    (2, 2, 3, 4),  # 4D
    (2, 2, 2, 3, 4),  # 5D
    (2, 1, 2, 2, 3, 4),  # 6D
    (1, 2, 1, 2, 2, 3, 4),  # 7D
    (2, 1, 2, 1, 2, 2, 3, 4)  # 8D
])
def test_roll_dimensions(mode, shape):
    """
    Feature: dimension coverage for roll operator.
    Description: test roll with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input(shape, np.float32)
    shifts = 1
    # For 0D tensors, dims should be None or 0
    dims = 0 if len(shape) > 0 else None

    torch_x = torch.Tensor(x)
    expect = generate_expect_forward_output(torch_x, shifts, dims)

    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, shifts, dims, torch.Tensor(grad))

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = roll_forward_func(ms_x, shifts, dims)
        output_grad = roll_backward_func(ms_x, shifts, dims)
    else:
        output = (jit(roll_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, shifts, dims)
        output_grad = (jit(roll_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, shifts, dims)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_roll_empty_tensor(mode):
    """
    Feature: Empty tensor roll test
    Description: Test mint.roll handling of empty tensors
    Expectation: Expect correct results
    """
    test_cases = [
        ((0,), 1, 0),
        ((2, 0), 1, 0),
        ((0, 3, 4), 1, 1),
    ]

    for shape, shifts, dims in test_cases:
        x = generate_random_input(shape, np.float32)
        torch_x = torch.Tensor(x)
        expect = generate_expect_forward_output(torch_x, shifts, dims)

        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, shifts, dims, torch.Tensor(grad))

        ms_x = ms.Tensor(x)

        if mode == 'pynative':
            context.set_context(mode=ms.PYNATIVE_MODE)
            output = roll_forward_func(ms_x, shifts, dims)
            output_grad = roll_backward_func(ms_x, shifts, dims)
        else:
            output = (jit(roll_forward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms_x, shifts, dims)
            output_grad = (jit(roll_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x, shifts, dims)

        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_roll_vmap(mode, batch_size):
    """
    Feature: vmap support for roll operator.
    Description: test roll with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 3, 4), np.float32)
    shifts = 1
    dims = 1

    torch_x = torch.tensor(x)
    expect = torch.stack([torch.roll(torch_x[i], shifts, dims)
                         for i in range(batch_size)])

    ms_x = ms.Tensor(x)

    def vmap_func(x):
        return mint.roll(x, shifts, dims)
    vmap_roll = vmap(vmap_func, in_axes=0)
    if mode == 'KBK':
        vmap_roll = jit(vmap_roll, backend="ms_backend", jit_level="O0")
    output = vmap_roll(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for vmap - compute gradient for each batch element
    # separately
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_list = []
    for i in range(batch_size):
        torch_x_i = torch.tensor(x[i], requires_grad=True)
        out_i = torch.roll(torch_x_i, shifts, dims)
        out_i.backward(torch.tensor(grad[i]))
        expect_grad_list.append(torch_x_i.grad.detach().numpy())
    expect_grad = np.stack(expect_grad_list)

    def forward_fn(x):
        return vmap_roll(x).sum()

    def vmap_roll_grad(x):
        return ops.grad(forward_fn, (0,))(x)

    if mode == 'KBK':
        vmap_roll_grad = jit(vmap_roll_grad, backend="ms_backend", jit_level="O0")
    output_grad = vmap_roll_grad(ms_x)
    allclose_nparray(
        expect_grad,
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_roll_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.roll functional interface
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3, 4), np.float32)
    shifts = 1
    dims = 0

    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, shifts, dims)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, shifts, dims, torch.tensor(grad))

    ms_x = ms.tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        ms_output = roll_forward_func(ms_x, shifts, dims)
        ms_output_grad = roll_backward_func(ms_x, shifts, dims)
    else:
        ms_output = (jit(roll_forward_func,
                         backend="ms_backend",
                         jit_level="O0"))(ms_x, shifts, dims)
        ms_output_grad = (jit(roll_backward_func,
                              backend="ms_backend",
                              jit_level="O0"))(ms_x, shifts, dims)

    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        ms_output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_roll_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.roll and torch_cpu computation results
    Expectation: Expect complete consistency with torch_cpu results
    """
    x = generate_random_input((2, 3, 4), np.float32)
    shifts = 2
    dims = 1

    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, shifts, dims)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), shifts, dims, torch.Tensor(grad))

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = roll_forward_func(ms_x, shifts, dims)
        output_grad = roll_backward_func(ms_x, shifts, dims)
    else:
        output = (jit(roll_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, shifts, dims)
        output_grad = (jit(roll_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, shifts, dims)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_roll_large_tensors(mode):
    """
    Feature: Large tensor roll test
    Description: Test mint.roll handling of large tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((100, 50), dtype)
    shifts = 10
    dims = 0

    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)

    expect_forward = generate_expect_forward_output(pt_tensor, shifts, dims)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        ms_forward = roll_forward_func(ms_tensor, shifts, dims)
    else:
        ms_forward = (jit(roll_forward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms_tensor, shifts, dims)

    allclose_nparray(
        expect_forward.detach().numpy(),
        ms_forward.asnumpy(),
        equal_nan=True)

    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(
            pt_tensor, shifts, dims, pt_grad)

        if mode == 'pynative':
            ms_grad = roll_backward_func(ms_tensor, shifts, dims)
        else:
            ms_grad = (jit(roll_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_tensor, shifts, dims)

        allclose_nparray(
            expect_backward.detach().numpy(),
            ms_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_roll_special_values(mode):
    """
    Feature: special value handling for roll operator.
    Description: test roll with inf and nan values.
    Expectation: results match PyTorch implementation.
    """
    # Test with inf values
    x_inf = np.array([[1.0, np.inf], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    shifts = 1
    dims = 0

    torch_x = torch.Tensor(x_inf)
    expect = generate_expect_forward_output(torch_x, shifts, dims)

    ms_x = ms.Tensor(x_inf)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = roll_forward_func(ms_x, shifts, dims)
    else:
        output = (jit(roll_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, shifts, dims)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for inf values
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x_inf), shifts, dims, torch.Tensor(grad))

    if mode == 'pynative':
        output_grad = roll_backward_func(ms_x, shifts, dims)
    else:
        output_grad = (jit(roll_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, shifts, dims)

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)

    # Test with nan values
    x_nan = np.array([[1.0, np.nan], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)

    torch_x = torch.Tensor(x_nan)
    expect = generate_expect_forward_output(torch_x, shifts, dims)

    ms_x = ms.Tensor(x_nan)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = roll_forward_func(ms_x, shifts, dims)
    else:
        output = (jit(roll_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, shifts, dims)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for nan values
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x_nan), shifts, dims, torch.Tensor(grad))

    if mode == 'pynative':
        output_grad = roll_backward_func(ms_x, shifts, dims)
    else:
        output_grad = (jit(roll_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, shifts, dims)

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shifts,dims', [
    (1, 0),        # Single shift, single dim
    (3, 1),        # Shift by 3
    (-1, 0),       # Negative shift
    (-2, 1),       # Negative shift on different dim
    ([1, 2], [0, 1]),  # Multiple shifts, multiple dims
    ([2, -1], [0, 1]),  # Mixed positive/negative shifts
])
def test_roll_shifts_dims(mode, shifts, dims):
    """
    Feature: Roll test with various shift and dim combinations
    Description: Test mint.roll with different shift amounts and dimensions
    Expectation: Expect correct results
    """
    x = generate_random_input((3, 4, 5), np.float32)

    torch_x = torch.Tensor(x)
    expect = generate_expect_forward_output(torch_x, shifts, dims)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), shifts, dims, torch.Tensor(grad))

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = roll_forward_func(ms_x, shifts, dims)
        output_grad = roll_backward_func(ms_x, shifts, dims)
    else:
        output = (jit(roll_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, shifts, dims)
        output_grad = (jit(roll_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, shifts, dims)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_roll_no_dims(mode):
    """
    Feature: Roll test without dims parameter
    Description: Test mint.roll with no dims specified (flatten behavior)
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3, 4), np.float32)
    shifts = 5

    torch_x = torch.Tensor(x)
    expect = generate_expect_forward_output(torch_x, shifts, None)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), shifts, None, torch.Tensor(grad))

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = roll_forward_func(ms_x, shifts, None)
        output_grad = roll_backward_func(ms_x, shifts, None)
    else:
        output = (jit(roll_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, shifts)
        output_grad = (jit(roll_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, shifts, None)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_roll_zero_shift(mode):
    """
    Feature: Roll test with zero shift
    Description: Test mint.roll with shift=0 (identity operation)
    Expectation: Output equals input
    """
    x = generate_random_input((2, 3, 4), np.float32)
    shifts = 0
    dims = 0

    torch_x = torch.Tensor(x)
    expect = generate_expect_forward_output(torch_x, shifts, dims)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, shifts, dims, torch.Tensor(grad))

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = roll_forward_func(ms_x, shifts, dims)
        output_grad = roll_backward_func(ms_x, shifts, dims)
    else:
        output = (jit(roll_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, shifts, dims)
        output_grad = (jit(roll_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, shifts, dims)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    # Verify output equals input for zero shift
    allclose_nparray(x, output.asnumpy(), equal_nan=True)

    # Test backward
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_roll_full_cycle(mode):
    """
    Feature: Roll test with full cycle shift
    Description: Test mint.roll with shift equal to dimension size
    Expectation: Output equals input (full rotation)
    """
    x = generate_random_input((2, 3, 4), np.float32)
    shifts = 3  # Equal to size of dimension 1
    dims = 1

    torch_x = torch.Tensor(x)
    expect = generate_expect_forward_output(torch_x, shifts, dims)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, shifts, dims, torch.Tensor(grad))

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = roll_forward_func(ms_x, shifts, dims)
        output_grad = roll_backward_func(ms_x, shifts, dims)
    else:
        output = (jit(roll_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, shifts, dims)
        output_grad = (jit(roll_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, shifts, dims)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    # Verify output equals input for full cycle
    allclose_nparray(x, output.asnumpy(), equal_nan=True)

    # Test backward
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_roll_non_contiguous(mode):
    """
    Feature: Non-contiguous input for roll.
    Description: Build non-contiguous tensors via mint.transpose; forward and backward.
    Expectation: match torch.roll; gradient on storage matches after transpose of MS grad.
    """
    np.random.seed(42)
    dtype = np.float32
    x_np = generate_random_input((2, 3, 5, 4), dtype)
    ms_x_nc = mint.transpose(ms.Tensor(x_np), 2, 3)
    pt_x_base = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    pt_x_nc = pt_x_base.transpose(2, 3)
    assert not ms_x_nc.is_contiguous()
    assert not pt_x_nc.is_contiguous()
    shifts = 1
    dims = 2
    expect = torch.roll(pt_x_nc, shifts, dims)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = roll_forward_func(ms_x_nc, shifts, dims)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        output = (jit(roll_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x_nc, shifts, dims)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect.backward(torch.tensor(grad))
    expect_grad_base = pt_x_base.grad.detach().numpy()

    if mode == 'pynative':
        output_grad = roll_backward_func(ms_x_nc, shifts, dims)
    else:
        output_grad = (jit(roll_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x_nc, shifts, dims)

    ms_grad_np = output_grad.asnumpy()
    ms_grad_base = np.transpose(ms_grad_np, (0, 1, 3, 2))
    allclose_nparray(
        expect_grad_base,
        ms_grad_base,
        rtol=0,
        atol=0,
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_roll_bf16(mode):
    """
    Feature: bfloat16 dtype for roll.
    Description: mint.roll with bfloat16 input; compare via float32 cast.
    Expectation: forward and backward match torch.roll after float cast.
    """
    np.random.seed(42)
    x_np = generate_random_input((2, 3, 4), np.float32)
    shifts = 1
    dims = 0
    ms_x = ms.Tensor(x_np, dtype=ms.bfloat16)
    pt_x = torch.tensor(x_np, dtype=torch.bfloat16, requires_grad=True)
    expect = torch.roll(pt_x, shifts, dims)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = roll_forward_func(ms_x, shifts, dims)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        output = (jit(roll_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, shifts, dims)

    allclose_nparray(
        expect.detach().to(torch.float32).numpy(),
        output.float().asnumpy(),
        rtol=0,
        atol=0,
        equal_nan=True)

    grad = generate_ones_grad(expect.shape, np.float32)
    expect.backward(torch.tensor(grad, dtype=torch.bfloat16))
    expect_grad = pt_x.grad

    if mode == 'pynative':
        output_grad = roll_backward_func(ms_x, shifts, dims)
    else:
        output_grad = (jit(roll_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, shifts, dims)

    allclose_nparray(
        expect_grad.detach().to(torch.float32).numpy(),
        output_grad.float().asnumpy(),
        rtol=0,
        atol=0,
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_roll_dynamic_shape(mode):
    """
    Feature: Dynamic shape for roll.
    Description: Same jit entry with two different 3D tensor shapes.
    Expectation: forward and backward match torch.roll for each shape.
    """
    np.random.seed(42)
    shifts = 1
    dims = 0
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    for shape in [(2, 3, 4), (3, 5, 6)]:
        x = generate_random_input(shape, np.float32)
        ms_x = ms.Tensor(x)
        pt_x = torch.tensor(x, dtype=torch.float32, requires_grad=True)
        expect = torch.roll(pt_x, shifts, dims)

        if mode == 'pynative':
            output = roll_forward_func(ms_x, shifts, dims)
            grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
            expect_grad = generate_expect_backward_output(
                torch.tensor(x), shifts, dims, torch.tensor(grad))
            output_grad = roll_backward_func(ms_x, shifts, dims)
        else:
            fwd_jit = jit(roll_forward_func, backend="ms_backend", jit_level="O0")
            bwd_jit = jit(roll_backward_func, backend="ms_backend", jit_level="O0")
            output = fwd_jit(ms_x, shifts, dims)
            grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
            expect_grad = generate_expect_backward_output(
                torch.tensor(x), shifts, dims, torch.tensor(grad))
            output_grad = bwd_jit(ms_x, shifts, dims)

        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            rtol=0,
            atol=0,
            equal_nan=True)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            rtol=0,
            atol=0,
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_roll_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.roll backward propagation is single operator
    implementation
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3, 4), np.float32)
    shifts = 2
    dims = 1
    expect = generate_expect_forward_output(torch.Tensor(x), shifts, dims)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), shifts, dims, torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = roll_forward_func(ms.Tensor(x), shifts, dims)
        output_grad = roll_backward_func(ms.Tensor(x), shifts, dims)
    else:
        output = (jit(roll_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), shifts, dims)
        output_grad = (jit(roll_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), shifts, dims)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)
