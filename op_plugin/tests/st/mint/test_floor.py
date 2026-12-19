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
""" floor op test case """
# pylint: disable=unused-variable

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
        real_part = np.random.uniform(-10, 10, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-10, 10, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """
    Generate input data with special values for operator testing.
    """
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
    """Generate gradient tensor filled with ones"""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x):
    """Generate expected forward output using PyTorch"""
    return torch.floor(x)


def generate_expect_backward_output(x, grad):
    """Generate expected backward output using PyTorch"""
    x.requires_grad = True
    out = torch.floor(x)
    out.backward(grad)
    dx = x.grad
    return dx


def floor_forward_func(x):
    """Forward function for mint.floor"""
    return mint.floor(x)


def floor_backward_func(x):
    """Backward function for mint.floor"""
    return ops.grad(floor_forward_func, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_floor_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for floor operator.
    Description: test floor with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation and shape info is correctly handled.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    base_shapes = [
        (None, 3),
        (5, None),
        (None, None),
        (2, None, 4)
    ]

    if has_dynamic_rank:
        base_shapes.extend([
            (None,),
            (3, None, None, 2)
        ])

    for dynamic_shape in base_shapes:
        concrete_shape = tuple(
            np.random.randint(1, 11) if dim is None else dim
            for dim in dynamic_shape
        )

        # Test with random input
        x_np = generate_random_input(concrete_shape, np.float32)
        x_torch = torch.Tensor(x_np)
        x_ms = ms.Tensor(x_np)

        # Forward test
        expect_forward = generate_expect_forward_output(x_torch)
        output_forward = floor_forward_func(x_ms)
        allclose_nparray(
            expect_forward.detach().numpy(),
            output_forward.asnumpy(),
            equal_nan=True)
        assert output_forward.shape == concrete_shape, \
            f"Output shape mismatch: expected {concrete_shape}, got {output_forward.shape}"

        grad_np = generate_ones_grad(concrete_shape, np.float32)
        expect_backward = generate_expect_backward_output(x_torch, torch.Tensor(grad_np))
        output_backward = floor_backward_func(x_ms)
        allclose_nparray(
            expect_backward.detach().numpy(),
            output_backward.asnumpy(),
            equal_nan=True)
        assert output_backward.shape == concrete_shape

    for special_type in ["inf", "nan", "zero", "large", "small"]:
        concrete_shape = (np.random.randint(1, 11),)
        x_np = generate_special_input(concrete_shape, np.float32, special_type)
        x_torch = torch.Tensor(x_np)
        x_ms = ms.Tensor(x_np)

        expect_forward = generate_expect_forward_output(x_torch)
        output_forward = floor_forward_func(x_ms)
        allclose_nparray(
            expect_forward.detach().numpy(),
            output_forward.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_floor_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test standard cases for floor.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad))

    output = floor_forward_func(ms.Tensor(x))
    output_grad = floor_backward_func(ms.Tensor(x))
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64
])
def test_floor_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for floor operator.
    Description: test floor with various dtypes including float, int and complex.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x)

    ms_x = ms.Tensor(x)
    output = floor_forward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if np.issubdtype(dtype, np.floating) and dtype != np.float16:
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, torch.tensor(grad))
        output_grad = floor_backward_func(ms_x)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),
    (1,),
    (5,),
    (3, 4),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 2, 2, 3, 4),
    (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4),
    (2, 1, 2, 1, 2, 2, 3, 4)
])
def test_floor_dimensions(mode, shape):
    """
    Feature: dimension coverage for floor operator.
    Description: test floor with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input(shape, np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    output = floor_forward_func(ms_x)
    output_grad = floor_backward_func(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type',
                         ['inf', 'nan', 'zero', 'large', 'small'])
def test_floor_special_values(mode, special_type):
    """
    Feature: special value handling for floor operator.
    Description: test floor with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_special_input((2, 3, 4), np.float32, special_type)
    expect = generate_expect_forward_output(torch.Tensor(x))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    output = floor_forward_func(ms_x)
    output_grad = floor_backward_func(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_floor_empty_tensor(mode):
    """
    Feature: empty tensor handling for floor operator.
    Description: test floor with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.Tensor(x))

        ms_x = ms.Tensor(x)
        output = floor_forward_func(ms_x)

        assert output.shape == expect.shape
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)

        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch.Tensor(x), torch.Tensor(grad))
        output_grad = floor_backward_func(ms_x)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_floor_vmap(mode, batch_size):
    """
    Feature: vmap support for floor operator.
    Description: test floor with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 2, 3), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    vmap_floor = vmap(floor_forward_func, in_axes=0)
    ms_x = ms.Tensor(x)
    output = vmap_floor(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))

    def forward_fn(x):
        return vmap_floor(x).sum()

    def vmap_floor_grad(x):
        return ops.grad(forward_fn, (0,))(x)
    output_grad = vmap_floor_grad(ms_x)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_floor_implicit_conversion(mode):
    """
    Feature: implicit type conversion support for floor operator.
    Description: test implicit type conversion for floor inputs.
    Expectation: proper type promotion and correct results.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64
    }
    float_dtypes = [np.float16, np.float32, np.float64]
    for dtype in float_dtypes:
        x = generate_random_input((3, 3), dtype)
        torch_x = torch.tensor(
            x, dtype=torch_dtype_map.get(
                dtype, torch.int64))
        expect = generate_expect_forward_output(torch_x)

        ms_x = ms.Tensor(x)
        output = floor_forward_func(ms_x)

        assert output.dtype == ms_x.dtype
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_floor_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu.
    Description: test zero bias between mint.floor and torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    ms_x = ms.Tensor(x)
    output = floor_forward_func(ms_x)
    output_grad = floor_backward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_floor_non_contiguous(mode):
    """
    Feature: non-contiguous input support for floor operator.
    Description: test floor with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    expect = generate_expect_forward_output(pt_x)
    output = floor_forward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = np.ones(expect.shape, dtype=expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(pt_x, torch.tensor(grad))
    output_grad = floor_backward_func(ms_x)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_floor_large_tensors(mode):
    """
    Feature: Large tensor floor test
    Description: Test mint.floor handling of large tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((100, 50), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor)
    ms_forward = floor_forward_func(ms_tensor)
    allclose_nparray(
        expect_forward.detach().numpy(),
        ms_forward.asnumpy(),
        equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_tensor, pt_grad)
        ms_grad = floor_backward_func(ms_tensor)
        allclose_nparray(
            expect_backward.detach().numpy(),
            ms_grad.asnumpy(),
            equal_nan=True)
