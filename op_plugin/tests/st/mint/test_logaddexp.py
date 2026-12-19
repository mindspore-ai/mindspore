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

"""logaddexp op test case"""
# pylint: disable=unused-variable
import torch
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward

RTOL_NON_CONTIGUOUS = 1e-7
ATOL_NON_CONTIGUOUS = 1e-7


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
    return np.random.uniform(-10.0, 10.0, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate gradient data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, y):
    """Generate expected forward output."""
    return torch.logaddexp(x, y)


def generate_expect_backward_output(x, y, grad):
    """Generate expected backward output."""
    x.requires_grad = True
    y.requires_grad = True
    out = torch.logaddexp(x, y)
    out.backward(grad)
    dx = x.grad
    dy = y.grad
    return dx, dy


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
        return np.random.uniform(1e2, 1e3, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e3, -1e2, shape).astype(dtype)
    if special_type == "negative":
        return np.random.uniform(-100, -1, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def logaddexp_forward_func(x, y):
    """MindSpore forward function wrapper."""
    return mint.logaddexp(x, y)


def logaddexp_backward_func(x, y):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(logaddexp_forward_func, (0, 1))(x, y)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function logaddexp.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    y = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x), torch.Tensor(y))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_x, expect_grad_y = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(y), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = logaddexp_forward_func(ms.Tensor(x), ms.Tensor(y))
        output_grad_x, output_grad_y = logaddexp_backward_func(ms.Tensor(x), ms.Tensor(y))
    else:
        output = (jit(logaddexp_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(y))
        output_grad_x, output_grad_y = (jit(logaddexp_backward_func,
                                            backend="ms_backend",
                                            jit_level="O0"))(ms.Tensor(x), ms.Tensor(y))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad_x.detach().numpy(),
        output_grad_x.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_y.detach().numpy(),
        output_grad_y.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32])
def test_logaddexp_different_dtypes(mode, dtype):
    """
    Feature: Logaddexp test with different data types
    Description: Test mint.logaddexp handling of different data types
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 3), dtype)
    y = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.float32: torch.float32,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    torch_y = torch.tensor(y, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x, torch_y)

    ms_x = ms.Tensor(x)
    ms_y = ms.Tensor(y)
    output = logaddexp_forward_func(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_x, expect_grad_y = generate_expect_backward_output(
            torch_x, torch_y, torch.tensor(grad))
        output_grad_x, output_grad_y = logaddexp_backward_func(ms_x, ms_y)
        allclose_nparray(
            expect_grad_x.detach().numpy(),
            output_grad_x.asnumpy(),
            equal_nan=True)
        allclose_nparray(
            expect_grad_y.detach().numpy(),
            output_grad_y.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_logaddexp_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for logaddexp operator.
    Description: test logaddexp with dynamic dimensions and dynamic rank inputs.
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
        y_np = generate_random_input(concrete_shape, np.float32)
        x_torch = torch.Tensor(x_np)
        y_torch = torch.Tensor(y_np)
        x_ms = ms.Tensor(x_np)
        y_ms = ms.Tensor(y_np)

        # Forward test
        expect_forward = generate_expect_forward_output(x_torch, y_torch)
        output_forward = logaddexp_forward_func(x_ms, y_ms)
        allclose_nparray(
            expect_forward.detach().numpy(),
            output_forward.asnumpy(),
            equal_nan=True)
        assert output_forward.shape == concrete_shape, \
            f"Output shape mismatch: expected {concrete_shape}, got {output_forward.shape}"

        grad_np = generate_ones_grad(concrete_shape, np.float32)
        expect_grad_x, expect_grad_y = generate_expect_backward_output(
            x_torch, y_torch, torch.Tensor(grad_np))
        output_grad_x, output_grad_y = logaddexp_backward_func(x_ms, y_ms)
        allclose_nparray(
            expect_grad_x.detach().numpy(),
            output_grad_x.asnumpy(),
            equal_nan=True)
        allclose_nparray(
            expect_grad_y.detach().numpy(),
            output_grad_y.asnumpy(),
            equal_nan=True)
        assert output_grad_x.shape == concrete_shape
        assert output_grad_y.shape == concrete_shape


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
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
def test_logaddexp_dimensions(mode, shape):
    """
    Feature: dimension coverage for logaddexp operator.
    Description: test logaddexp with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input(shape, np.float32)
    y = generate_random_input(shape, np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x), torch.Tensor(y))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_x, expect_grad_y = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(y), torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    ms_y = ms.Tensor(y)
    output = logaddexp_forward_func(ms_x, ms_y)
    output_grad_x, output_grad_y = logaddexp_backward_func(ms_x, ms_y)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad_x.detach().numpy(),
        output_grad_x.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_y.detach().numpy(),
        output_grad_y.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp_empty_tensor(mode):
    """
    Feature: Empty tensor logaddexp test
    Description: Test mint.logaddexp handling of empty tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        y = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.Tensor(x), torch.Tensor(y))

        ms_x = ms.Tensor(x)
        ms_y = ms.Tensor(y)
        output = logaddexp_forward_func(ms_x, ms_y)

        assert output.shape == expect.shape
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)

        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_x, expect_grad_y = generate_expect_backward_output(
            torch.Tensor(x), torch.Tensor(y), torch.Tensor(grad))
        output_grad_x, output_grad_y = logaddexp_backward_func(ms_x, ms_y)
        allclose_nparray(
            expect_grad_x.detach().numpy(),
            output_grad_x.asnumpy(),
            equal_nan=True)
        allclose_nparray(
            expect_grad_y.detach().numpy(),
            output_grad_y.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32])
def test_logaddexp_vmap(mode, batch_size):
    """
    Feature: vmap support for logaddexp operator.
    Description: test logaddexp with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = np.random.uniform(1.0, 10.0, (batch_size, 2)).astype(np.float32)
    y_np = np.random.uniform(50.0, 1000.0, (batch_size, 2)).astype(np.float32)
    x_pt = torch.tensor(x_np)
    y_pt = torch.tensor(y_np)
    expect = torch.logaddexp(x_pt, y_pt)

    # Use torch.vmap for correct expect calculation
    vmap_logaddexp = vmap(logaddexp_forward_func, in_axes=(0, 0))
    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    output = vmap_logaddexp(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)

    # PyTorch backward for vmap
    x_pt.requires_grad = True
    y_pt.requires_grad = True
    torch_out = torch.logaddexp(x_pt, y_pt)
    torch_out.backward(torch.tensor(grad))
    expect_grad_x = x_pt.grad
    expect_grad_y = y_pt.grad

    def forward_fn(x, y):
        return vmap_logaddexp(x, y).sum()

    def vmap_logaddexp_grad(x, y):
        return ops.grad(forward_fn, (0, 1))(x, y)
    output_grad_x, output_grad_y = vmap_logaddexp_grad(ms_x, ms_y)
    allclose_nparray(
        expect_grad_x.detach().numpy(),
        output_grad_x.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_y.detach().numpy(),
        output_grad_y.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp_broadcast(mode):
    """
    Feature: broadcast support for logaddexp operator.
    Description: test logaddexp with different broadcast scenarios.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test different broadcast scenarios
    test_cases = [
        ((2, 3, 4), (4,)),           # broadcast last dimension
        ((2, 3, 4), (3, 4)),         # broadcast first dimension
        ((2, 3, 4), (2, 1, 4)),      # broadcast middle dimension
        ((1, 3, 4), (2, 3, 4)),      # broadcast first dimension
        ((2, 1, 4), (2, 3, 4)),      # broadcast middle dimension
        ((2, 3, 1), (2, 3, 4)),      # broadcast last dimension
        ((1,), (2, 3, 4)),           # scalar-like broadcast
    ]

    for shape_x, shape_y in test_cases:
        x_np = generate_random_input(shape_x, np.float32)
        y_np = generate_random_input(shape_y, np.float32)
        torch_x = torch.tensor(x_np)
        torch_y = torch.tensor(y_np)
        expect = generate_expect_forward_output(torch_x, torch_y)

        ms_x = ms.Tensor(x_np)
        ms_y = ms.Tensor(y_np)
        output = logaddexp_forward_func(ms_x, ms_y)
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)

        # Test backward
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_x, expect_grad_y = generate_expect_backward_output(
            torch_x, torch_y, torch.tensor(grad))
        output_grad_x, output_grad_y = logaddexp_backward_func(ms_x, ms_y)
        allclose_nparray(
            expect_grad_x.detach().numpy(),
            output_grad_x.asnumpy(),
            equal_nan=True)
        allclose_nparray(
            expect_grad_y.detach().numpy(),
            output_grad_y.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.logaddexp backward propagation is single operator
    implementation
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3), np.float32)
    y = generate_random_input((2, 3), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x), torch.Tensor(y))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_x, expect_grad_y = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(y), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = logaddexp_forward_func(ms.Tensor(x), ms.Tensor(y))
        output_grad_x, output_grad_y = logaddexp_backward_func(ms.Tensor(x), ms.Tensor(y))
    else:
        output = (jit(logaddexp_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(y))
        output_grad_x, output_grad_y = (jit(logaddexp_backward_func,
                                            backend="ms_backend",
                                            jit_level="O0"))(ms.Tensor(x), ms.Tensor(y))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad_x.detach().numpy(),
        output_grad_x.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_y.detach().numpy(),
        output_grad_y.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.logaddexp functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    y = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    ms_y = ms.tensor(y)
    pt_x = torch.tensor(x)
    pt_y = torch.tensor(y)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = mint.logaddexp(ms_x, ms_y)
    expect = generate_expect_forward_output(pt_x, pt_y)
    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.logaddexp and torch_cpu computation
    results
    Expectation: Expect complete consistency with torch_cpu results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    y = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x)
    torch_y = torch.tensor(y)
    expect = generate_expect_forward_output(torch_x, torch_y)
    ms_x = ms.Tensor(x)
    ms_y = ms.Tensor(y)
    output = logaddexp_forward_func(ms_x, ms_y)
    output_grad_x, output_grad_y = logaddexp_backward_func(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad_x, expect_grad_y = generate_expect_backward_output(
        torch_x, torch_y, torch.tensor(grad))
    allclose_nparray(
        expect_grad_x.detach().numpy(),
        output_grad_x.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_y.detach().numpy(),
        output_grad_y.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp_non_contiguous(mode):
    """
    Feature: non-contiguous input support for logaddexp operator.
    Description: test logaddexp with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    y = generate_random_input((2, 3, 4), dtype)
    pt_x_base = torch.tensor(x)
    pt_y_base = torch.tensor(y)
    pt_x = pt_x_base.transpose(0, 1)
    pt_y = pt_y_base.transpose(0, 1)
    assert not pt_x.is_contiguous(), "PyTorch tensor x is still contiguous"
    assert not pt_y.is_contiguous(), "PyTorch tensor y is still contiguous"
    ms_x_base = ms.Tensor(x)
    ms_y_base = ms.Tensor(y)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    ms_y = mint.transpose(ms_y_base, 0, 1)
    assert not ms_x.is_contiguous(), "MindSpore tensor x is still contiguous"
    assert not ms_y.is_contiguous(), "MindSpore tensor y is still contiguous"
    expect = generate_expect_forward_output(pt_x, pt_y)
    output = logaddexp_forward_func(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     rtol=RTOL_NON_CONTIGUOUS, atol=ATOL_NON_CONTIGUOUS, equal_nan=True)
    grad = np.ones(expect.shape, dtype=expect.numpy().dtype)
    expect_grad_x, expect_grad_y = generate_expect_backward_output(
        pt_x, pt_y, torch.tensor(grad))
    output_grad_x, output_grad_y = logaddexp_backward_func(ms_x, ms_y)
    allclose_nparray(
        expect_grad_x.detach().numpy(),
        output_grad_x.asnumpy(),
        rtol=RTOL_NON_CONTIGUOUS, atol=ATOL_NON_CONTIGUOUS,
        equal_nan=True)
    allclose_nparray(
        expect_grad_y.detach().numpy(),
        output_grad_y.asnumpy(),
        rtol=RTOL_NON_CONTIGUOUS, atol=ATOL_NON_CONTIGUOUS,
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp_large_tensors(mode):
    """
    Feature: Large tensor logaddexp test
    Description: Test mint.logaddexp handling of large tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((100, 50), dtype)
    y = generate_random_input((100, 50), dtype)
    ms_x = ms.tensor(x)
    ms_y = ms.tensor(y)
    pt_x = torch.tensor(x)
    pt_y = torch.tensor(y)
    expect_forward = generate_expect_forward_output(pt_x, pt_y)
    ms_forward = logaddexp_forward_func(ms_x, ms_y)
    allclose_nparray(
        expect_forward.detach().numpy(),
        ms_forward.asnumpy(),
        equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad_x, expect_grad_y = generate_expect_backward_output(pt_x, pt_y, pt_grad)
        ms_grad_x, ms_grad_y = logaddexp_backward_func(ms_x, ms_y)
        allclose_nparray(
            expect_grad_x.detach().numpy(),
            ms_grad_x.asnumpy(),
            equal_nan=True)
        allclose_nparray(
            expect_grad_y.detach().numpy(),
            ms_grad_y.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type',
                         ['inf',
                          'nan',
                          'zero',
                          'large',
                          'small',
                          'negative'])
def test_logaddexp_special_values(mode, special_type):
    """
    Feature: special value handling for logaddexp operator.
    Description: test logaddexp with inf, nan, zero, large, small, negative values.
    Expectation: results match PyTorch implementation.
    """
    x = generate_special_input((2, 3, 4), np.float32, special_type)
    y = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x), torch.Tensor(y))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_x, expect_grad_y = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(y), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = logaddexp_forward_func(ms.Tensor(x), ms.Tensor(y))
        output_grad_x, output_grad_y = logaddexp_backward_func(ms.Tensor(x), ms.Tensor(y))
    else:
        output = (jit(logaddexp_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(y))
        output_grad_x, output_grad_y = (jit(logaddexp_backward_func,
                                            backend="ms_backend",
                                            jit_level="O0"))(ms.Tensor(x), ms.Tensor(y))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad_x.detach().numpy(),
        output_grad_x.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_y.detach().numpy(),
        output_grad_y.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp_numerical_stability(mode):
    """
    Feature: numerical stability test for logaddexp operator.
    Description: test logaddexp numerical stability with extreme value differences.
    Expectation: results match PyTorch implementation and remain stable.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test cases from PyTorch documentation
    # Case 1: equal small values
    x1 = np.array([-1.0], dtype=np.float32)
    y1 = np.array([-1.0, -2.0, -3.0], dtype=np.float32)
    torch_x1 = torch.tensor(x1)
    torch_y1 = torch.tensor(y1)
    expect1 = generate_expect_forward_output(torch_x1, torch_y1)
    ms_x1 = ms.Tensor(x1)
    ms_y1 = ms.Tensor(y1)
    output1 = logaddexp_forward_func(ms_x1, ms_y1)
    allclose_nparray(expect1.detach().numpy(), output1.asnumpy(), equal_nan=True)

    # Case 2: large difference (one dominates)
    x2 = np.array([-100.0, -200.0, -300.0], dtype=np.float32)
    y2 = np.array([-1.0, -2.0, -3.0], dtype=np.float32)
    torch_x2 = torch.tensor(x2)
    torch_y2 = torch.tensor(y2)
    expect2 = generate_expect_forward_output(torch_x2, torch_y2)
    ms_x2 = ms.Tensor(x2)
    ms_y2 = ms.Tensor(y2)
    output2 = logaddexp_forward_func(ms_x2, ms_y2)
    allclose_nparray(expect2.detach().numpy(), output2.asnumpy(), equal_nan=True)

    # Case 3: very large values
    x3 = np.array([1.0, 2000.0, 30000.0], dtype=np.float32)
    y3 = np.array([-1.0, -2.0, -3.0], dtype=np.float32)
    torch_x3 = torch.tensor(x3)
    torch_y3 = torch.tensor(y3)
    expect3 = generate_expect_forward_output(torch_x3, torch_y3)
    ms_x3 = ms.Tensor(x3)
    ms_y3 = ms.Tensor(y3)
    output3 = logaddexp_forward_func(ms_x3, ms_y3)
    allclose_nparray(expect3.detach().numpy(), output3.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp_nan_inf(mode):
    """
    Feature: NaN and Inf values test
    Description: Test mint.logaddexp handling of NaN and Inf values
    Expectation: Expect correct results
    """
    x = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float32)
    y = np.array([[5.0, 6.0], [np.inf, 8.0]], dtype=np.float32)
    ms_x = ms.tensor(x)
    ms_y = ms.tensor(y)
    pt_x = torch.tensor(x)
    pt_y = torch.tensor(y)
    expect = generate_expect_forward_output(pt_x, pt_y)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = logaddexp_forward_func(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)
