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

"""clamp op test case"""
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
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, min_val=None, max_val=None):
    """Generate test data."""
    return torch.clamp(x, min=min_val, max=max_val)


def generate_expect_backward_output(x, grad, min_val=None, max_val=None):
    """Generate test data."""
    x.requires_grad = True
    out = torch.clamp(x, min=min_val, max=max_val)
    out.backward(grad)
    dx = x.grad
    return dx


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
    if special_type == "half":
        return np.full(shape, 0.5, dtype=dtype)
    return generate_random_input(shape, dtype)


def clamp_forward_func(x, min_val=None, max_val=None):
    """MindSpore forward function wrapper."""
    return mint.clamp(x, min=min_val, max=max_val)


def clamp_backward_func(x, min_val=None, max_val=None):
    """MindSpore backward (grad) function wrapper."""
    def forward_fn(input_tensor):
        return mint.clamp(input_tensor, min=min_val, max=max_val)
    return ops.grad(forward_fn, (0,))(x)


def clamp_forward_func_with_edge(x, min_val=-1.0, max_val=1.0):
    """MindSpore forward function wrapper with edge cases."""
    return mint.clamp(x, min=min_val, max=max_val)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_clamp_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function clamp.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    min_val = -2.0
    max_val = 2.0
    expect = generate_expect_forward_output(torch.Tensor(x), min_val, max_val)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad), min_val, max_val)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = clamp_forward_func(ms.Tensor(x), min_val, max_val)
        output_grad = clamp_backward_func(ms.Tensor(x), min_val, max_val)
    else:
        output = (jit(clamp_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), min_val, max_val)
        output_grad = (jit(clamp_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), min_val, max_val)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_clamp_with_min(mode):
    """
    Feature: clamp with min only.
    Description: test function clamp with min value only.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    min_val = -1.5
    expect = generate_expect_forward_output(torch.Tensor(x), min_val, None)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad), min_val, None)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = clamp_forward_func(ms.Tensor(x), min_val=min_val)
        output_grad = clamp_backward_func(ms.Tensor(x), min_val=min_val)
    else:
        output = (jit(clamp_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), min_val=min_val, max_val=None)
        output_grad = (jit(clamp_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), min_val=min_val, max_val=None)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_clamp_with_max(mode):
    """
    Feature: clamp with max only.
    Description: test function clamp with max value only.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    max_val = 1.5
    expect = generate_expect_forward_output(torch.Tensor(x), None, max_val)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad), None, max_val)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = clamp_forward_func(ms.Tensor(x), max_val=max_val)
        output_grad = clamp_backward_func(ms.Tensor(x), max_val=max_val)
    else:
        output = (jit(clamp_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), min_val=None, max_val=max_val)
        output_grad = (jit(clamp_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), min_val=None, max_val=max_val)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_clamp_different_dtypes(mode, dtype):
    """
    Feature: Clamp test with different data types
    Description: Test mint.clamp handling of different data types
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 3), dtype)
    min_val = -1.0
    max_val = 1.0
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x, min_val, max_val)

    ms_x = ms.Tensor(x)
    output = clamp_forward_func(ms_x, min_val, max_val)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if np.issubdtype(dtype, np.floating) and dtype != np.float16:
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, torch.tensor(grad), min_val, max_val)
        output_grad = clamp_backward_func(ms_x, min_val, max_val)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_clamp_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for clamp operator.
    Description: test clamp with dynamic dimensions and dynamic rank inputs.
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
        min_val = -2.0
        max_val = 2.0
        x_torch = torch.Tensor(x_np)
        x_ms = ms.Tensor(x_np)

        # Forward test
        expect_forward = generate_expect_forward_output(x_torch, min_val, max_val)
        output_forward = clamp_forward_func(x_ms, min_val, max_val)
        allclose_nparray(
            expect_forward.detach().numpy(),
            output_forward.asnumpy(),
            equal_nan=True)
        assert output_forward.shape == concrete_shape, \
            f"Output shape mismatch: expected {concrete_shape}, got {output_forward.shape}"

        grad_np = generate_ones_grad(concrete_shape, np.float32)
        expect_backward = generate_expect_backward_output(
            x_torch, torch.Tensor(grad_np), min_val, max_val)
        output_backward = clamp_backward_func(x_ms, min_val, max_val)
        allclose_nparray(
            expect_backward.detach().numpy(),
            output_backward.asnumpy(),
            equal_nan=True)
        assert output_backward.shape == concrete_shape

    for special_type in ["inf", "zero", "large", "small"]:
        concrete_shape = (np.random.randint(1, 11),)
        x_np = generate_special_input(concrete_shape, np.float32, special_type)
        min_val = -1.0
        max_val = 1.0
        x_torch = torch.Tensor(x_np)
        x_ms = ms.Tensor(x_np)

        expect_forward = generate_expect_forward_output(x_torch, min_val, max_val)
        output_forward = clamp_forward_func(x_ms, min_val, max_val)
        allclose_nparray(
            expect_forward.detach().numpy(),
            output_forward.asnumpy(),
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
def test_clamp_dimensions(mode, shape):
    """
    Feature: dimension coverage for clamp operator.
    Description: test clamp with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input(shape, np.float32)
    min_val = -1.0
    max_val = 1.0
    expect = generate_expect_forward_output(torch.Tensor(x), min_val, max_val)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad), min_val, max_val)

    ms_x = ms.Tensor(x)
    output = clamp_forward_func(ms_x, min_val, max_val)
    output_grad = clamp_backward_func(ms_x, min_val, max_val)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_clamp_empty_tensor(mode):
    """
    Feature: Empty tensor clamp test
    Description: Test mint.clamp handling of empty tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        min_val = -1.0
        max_val = 1.0
        expect = generate_expect_forward_output(torch.Tensor(x), min_val, max_val)

        ms_x = ms.Tensor(x)
        output = clamp_forward_func(ms_x, min_val, max_val)

        assert output.shape == expect.shape
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)

        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch.Tensor(x), torch.Tensor(grad), min_val, max_val)
        output_grad = clamp_backward_func(ms_x, min_val, max_val)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_clamp_vmap(mode, batch_size):
    """
    Feature: vmap support for clamp operator.
    Description: test clamp with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 2, 3), np.float32)
    min_val = -1.0
    max_val = 1.0
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, min_val, max_val)
    vmap_clamp = vmap(clamp_forward_func_with_edge, in_axes=0)
    ms_x = ms.Tensor(x)
    output = vmap_clamp(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad), min_val, max_val)

    def forward_fn(x):
        return vmap_clamp(x).sum()

    def vmap_clamp_grad(x):
        return ops.grad(forward_fn, (0,))(x)
    output_grad = vmap_clamp_grad(ms_x)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_clamp_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.clamp backward propagation is single operator
    implementation
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3), np.float32)
    min_val = -1.5
    max_val = 1.5
    expect = generate_expect_forward_output(torch.Tensor(x), min_val, max_val)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad), min_val, max_val)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = clamp_forward_func(ms.Tensor(x), min_val, max_val)
        output_grad = clamp_backward_func(ms.Tensor(x), min_val, max_val)
    else:
        output = (jit(clamp_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), min_val, max_val)
        output_grad = (jit(clamp_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), min_val, max_val)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_clamp_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.clamp functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    min_val = -1.0
    max_val = 1.0
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = mint.clamp(ms_x, min=min_val, max=max_val)
    expect = generate_expect_forward_output(pt_x, min_val, max_val)
    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_clamp_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.clamp and torch_cpu computation
    results
    Expectation: Expect complete consistency with torch_cpu results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    min_val = -2.0
    max_val = 2.0
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, min_val, max_val)
    ms_x = ms.Tensor(x)
    output = clamp_forward_func(ms_x, min_val, max_val)
    output_grad = clamp_backward_func(ms_x, min_val, max_val)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad), min_val, max_val)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_clamp_non_contiguous(mode):
    """
    Feature: non-contiguous input support for clamp operator.
    Description: test clamp with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    min_val = -10.0
    max_val = 10.0
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous(), "PyTorch tensor is still contiguous"
    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous(), "MindSpore tensor is still contiguous"
    expect = generate_expect_forward_output(pt_x, min_val, max_val)
    output = clamp_forward_func(ms_x, min_val, max_val)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = np.ones(expect.shape, dtype=expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(pt_x, torch.tensor(grad), min_val, max_val)
    output_grad = clamp_backward_func(ms_x, min_val, max_val)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_clamp_large_tensors(mode):
    """
    Feature: Large tensor clamp test
    Description: Test mint.clamp handling of large tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((100, 50), dtype)
    min_val = -5.0
    max_val = 5.0
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor, min_val, max_val)
    ms_forward = clamp_forward_func(ms_tensor, min_val, max_val)
    allclose_nparray(
        expect_forward.detach().numpy(),
        ms_forward.asnumpy(),
        equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_tensor, pt_grad, min_val, max_val)
        ms_grad = clamp_backward_func(ms_tensor, min_val, max_val)
        allclose_nparray(
            expect_backward.detach().numpy(),
            ms_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type',
                         ['inf',
                          'zero',
                          'large',
                          'small',
                          'half',
                          'one'])
def test_clamp_special_values(mode, special_type):
    """
    Feature: special value handling for clamp operator.
    Description: test clamp with inf, zero, large, small, half and one values.
    Expectation: results match PyTorch implementation.
    """
    x = generate_special_input((2, 3, 4), np.float32, special_type)
    min_val = -1.0
    max_val = 1.0
    expect = generate_expect_forward_output(torch.Tensor(x), min_val, max_val)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad), min_val, max_val)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = clamp_forward_func(ms.Tensor(x), min_val, max_val)
        output_grad = clamp_backward_func(ms.Tensor(x), min_val, max_val)
    else:
        output = (jit(clamp_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), min_val, max_val)
        output_grad = (jit(clamp_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), min_val, max_val)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)
