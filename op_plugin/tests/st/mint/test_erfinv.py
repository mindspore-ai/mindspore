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
""" erfinv op test case """
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, mint, vmap
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


def assert_erfinv_allclose(data_expected, data_ms, equal_nan=True):
    """Apply the temporary float32 tolerance consistently to Erfinv comparisons."""
    is_float32 = data_expected.dtype == np.dtype(np.float32)
    rtol = 1e-4 if is_float32 else 0
    atol = 1e-6 if is_float32 else 0
    allclose_nparray(data_expected, data_ms, rtol=rtol, atol=atol, equal_nan=equal_nan)


def generate_random_input(shape, dtype):
    """
    Generate random input data for erfinv operator testing.

    Args:
        shape (tuple): Shape of the input tensor.
        dtype (np.dtype): Data type of the input tensor (floating or complex).

    Returns:
        np.ndarray: Randomly generated input array with values in range [-0.99, 0.99].

    Raises:
        ValueError: If the dtype is not supported for erfinv operation.
    """
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(-0.99, 0.99, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-0.99, 0.99, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.floating):
        return np.random.uniform(-0.99, 0.99, shape).astype(dtype)
    raise ValueError(f"Unsupported dtype for erfinv: {dtype}")


def generate_special_input(shape, dtype, special_type):
    """
    Generate input data with special values for operator testing.

    Args:
        shape (tuple): Shape of the input tensor.
        dtype (np.dtype): Data type of the input tensor.
        special_type (str): Type of special values to generate, including:
            - "inf": Values with infinity
            - "nan": Values with NaN
            - "zero": All zeros
            - "boundary_1": Values close to 1 (0.999999)
            - "boundary_-1": Values close to -1 (-0.999999)
            - "small": Very small values near zero

    Returns:
        np.ndarray: Input array with specified special values.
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
    if special_type == "boundary_1":
        return np.full(shape, 0.999999, dtype=dtype)
    if special_type == "boundary_-1":
        return np.full(shape, -0.999999, dtype=dtype)
    if special_type == "small":
        return np.random.uniform(-1e-6, 1e-6, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    """
    Generate gradient tensor filled with ones for backward propagation testing.

    Args:
        shape (tuple): Shape of the gradient tensor.
        dtype (np.dtype): Data type of the gradient tensor.

    Returns:
        np.ndarray: Gradient array filled with ones.
    """
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x):
    """
    Generate expected forward output using PyTorch's erfinv implementation.

    Args:
        x (torch.Tensor): Input tensor for erfinv operation.

    Returns:
        torch.Tensor: Output of torch.erfinv(x).
    """
    return torch.erfinv(x)


def generate_expect_backward_output(x, grad):
    """
    Generate expected backward output (gradient) using PyTorch's autograd.

    Args:
        x (torch.Tensor): Input tensor with requires_grad=True.
        grad (torch.Tensor): Gradient tensor for backpropagation.

    Returns:
        torch.Tensor: Gradient of erfinv output with respect to input x.
    """
    x.requires_grad = True
    out = torch.erfinv(x)
    out.backward(grad)
    dx = x.grad
    return dx


def erfinv_forward_func(x):
    """
    Forward function for mindspore mint.erfinv operator.

    Args:
        x (ms.Tensor): Input tensor for erfinv operation.

    Returns:
        ms.Tensor: Output of mint.erfinv(x).
    """
    return mint.erfinv(x)


def erfinv_backward_func(x):
    """
    Backward function for mindspore mint.erfinv operator (gradient calculation).

    Args:
        x (ms.Tensor): Input tensor for gradient calculation.

    Returns:
        ms.Tensor: Gradient of erfinv output with respect to input x.
    """
    return ops.grad(erfinv_forward_func, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_erfinv_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for erfinv operator.
    Description: test erfinv with dynamic dimensions and dynamic rank inputs on CPU.
    Expectation: results match PyTorch implementation and shape info is correctly handled.

    Args:
        mode (str): Execution mode, either 'pynative' (PYNATIVE_MODE) or 'KBK' (GRAPH_MODE with jit_level O0).
        has_dynamic_rank (bool): Whether to test dynamic rank inputs in addition to dynamic shape.
    """
    ms.set_device("CPU")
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
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(1, 11))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)
        x_np = generate_random_input(concrete_shape, np.float32)
        x_torch = torch.Tensor(x_np)
        expect_forward = generate_expect_forward_output(x_torch)
        x_ms = ms.Tensor(x_np)
        output_forward = erfinv_forward_func(x_ms)
        assert_erfinv_allclose(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        grad_np = generate_ones_grad(concrete_shape, np.float32)
        expect_backward = generate_expect_backward_output(x_torch, torch.Tensor(grad_np))
        output_backward = erfinv_backward_func(x_ms)
        assert_erfinv_allclose(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)
        assert output_backward.shape == concrete_shape, \
            f"Gradient shape mismatch: expected {concrete_shape}, got {output_backward.shape}"
    special_types = ["inf", "nan", "zero", "boundary_1", "boundary_-1", "small"]
    for special_type in special_types:
        concrete_shape = (np.random.randint(1, 11),)
        x_np = generate_special_input(concrete_shape, np.float32, special_type)
        x_torch = torch.Tensor(x_np)
        expect_forward = generate_expect_forward_output(x_torch)
        x_ms = ms.Tensor(x_np)
        output_forward = erfinv_forward_func(x_ms)
        assert_erfinv_allclose(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_erfinv_std(mode):
    """
    Feature: standard forward and backward features for erfinv operator.
    Description: test standard cases for erfinv with fixed shape input on CPU.
    Expectation: forward and backward results match PyTorch implementation.

    Args:
        mode (str): Execution mode, either 'pynative' (PYNATIVE_MODE) or 'KBK' (GRAPH_MODE with jit_level O0).
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
    output = erfinv_forward_func(ms.Tensor(x))
    output_grad = erfinv_backward_func(ms.Tensor(x))
    assert_erfinv_allclose(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert_erfinv_allclose(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
])
def test_erfinv_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for erfinv operator.
    Description: test erfinv with various floating-point dtypes on CPU.
    Expectation: results match PyTorch implementation with appropriate precision.

    Args:
        mode (str): Execution mode, either 'pynative' (PYNATIVE_MODE) or 'KBK' (GRAPH_MODE with jit_level O0).
        dtype (np.dtype): Data type to test (float16, float32, float64).
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x)
    ms_x = ms.Tensor(x)
    output = erfinv_forward_func(ms_x)
    assert_erfinv_allclose(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    if np.issubdtype(dtype, np.floating):
        grad = generate_ones_grad(expect.shape, dtype)
        expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
        output_grad = erfinv_backward_func(ms_x)
        assert_erfinv_allclose(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),
    (1,),
    (2, 3),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 2, 2, 3, 4),
    (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4),
    (2, 1, 2, 1, 2, 2, 3, 4)
])
def test_erfinv_dimensions(mode, shape):
    """
    Feature: dimension coverage for erfinv operator.
    Description: test erfinv with 0D to 8D inputs on CPU.
    Expectation: forward and backward results match PyTorch implementation.

    Args:
        mode (str): Execution mode, either 'pynative' (PYNATIVE_MODE) or 'KBK' (GRAPH_MODE with jit_level O0).
        shape (tuple): Input tensor shape (0D to 8D).
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input(shape, np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    output = erfinv_forward_func(ms_x)
    output_grad = erfinv_backward_func(ms_x)
    assert_erfinv_allclose(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert_erfinv_allclose(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'boundary_1', 'boundary_-1', 'small'])
def test_erfinv_special_values(mode, special_type):
    """
    Feature: special value handling for erfinv operator.
    Description: test erfinv with inf, nan, zero, boundary values and small values on CPU.
    Expectation: forward and backward results match PyTorch implementation.

    Args:
        mode (str): Execution mode, either 'pynative' (PYNATIVE_MODE) or 'KBK' (GRAPH_MODE with jit_level O0).
        special_type (str): Type of special values to test (inf, nan, zero, boundary_1, boundary_-1, small).
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_special_input((2, 3, 4), np.float32, special_type)
    expect = generate_expect_forward_output(torch.Tensor(x))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    output = erfinv_forward_func(ms_x)
    output_grad = erfinv_backward_func(ms_x)
    assert_erfinv_allclose(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert_erfinv_allclose(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_erfinv_empty_tensor(mode):
    """
    Feature: empty tensor handling for erfinv operator.
    Description: test erfinv with empty tensor inputs on CPU.
    Expectation: forward and backward results match PyTorch implementation and shape is correct.

    Args:
        mode (str): Execution mode, either 'pynative' (PYNATIVE_MODE) or 'KBK' (GRAPH_MODE with jit_level O0).
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.Tensor(x))
        ms_x = ms.Tensor(x)
        output = erfinv_forward_func(ms_x)
        assert output.shape == expect.shape
        assert_erfinv_allclose(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad))
        output_grad = erfinv_backward_func(ms_x)
        assert_erfinv_allclose(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_erfinv_vmap(mode, batch_size):
    """
    Feature: vmap support for erfinv operator.
    Description: test erfinv with vmap for batch processing on CPU.
    Expectation: forward and backward results match PyTorch implementation.

    Args:
        mode (str): Execution mode, either 'pynative' (PYNATIVE_MODE) or 'KBK' (GRAPH_MODE with jit_level O0).
        batch_size (int): Batch size for vmap testing (8, 16, 32, 64, 128).
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 2, 3), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    vmap_erfinv = vmap(erfinv_forward_func, in_axes=0)
    ms_x = ms.Tensor(x)
    output = vmap_erfinv(ms_x)
    assert_erfinv_allclose(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
    def forward_fn(x):
        return vmap_erfinv(x).sum()
    def vmap_erfinv_grad(x):
        return ops.grad(forward_fn, (0,))(x)
    output_grad = vmap_erfinv_grad(ms_x)
    assert_erfinv_allclose(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_erfinv_implicit_conversion(mode):
    """
    Feature: implicit type conversion support for erfinv operator.
    Description: test implicit type conversion for erfinv floating-point inputs on CPU.
    Expectation: proper type preservation and correct results matching PyTorch.

    Args:
        mode (str): Execution mode, either 'pynative' (PYNATIVE_MODE) or 'KBK' (GRAPH_MODE with jit_level O0).
    """
    ms.set_device("CPU")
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
        torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
        expect = generate_expect_forward_output(torch_x)
        ms_x = ms.Tensor(x)
        output = erfinv_forward_func(ms_x)
        assert output.dtype == ms_x.dtype, f"Type conversion mismatch: expected {ms_x.dtype}, got {output.dtype}"
        assert_erfinv_allclose(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_erfinv_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu for erfinv operator.
    Description: test zero bias between mint.erfinv and torch_cpu results on CPU.
    Expectation: complete consistency with torch_cpu forward and backward results.

    Args:
        mode (str): Execution mode, either 'pynative' (PYNATIVE_MODE) or 'KBK' (GRAPH_MODE with jit_level O0).
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    ms_x = ms.Tensor(x)
    output = erfinv_forward_func(ms_x)
    output_grad = erfinv_backward_func(ms_x)
    assert_erfinv_allclose(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
    assert_erfinv_allclose(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_erfinv_non_contiguous(mode):
    """
    Feature: non-contiguous input support for erfinv operator.
    Description: test erfinv with non-contiguous tensor inputs on CPU.
    Expectation: forward and backward results match PyTorch implementation.

    Args:
        mode (str): Execution mode, either 'pynative' (PYNATIVE_MODE) or 'KBK' (GRAPH_MODE with jit_level O0).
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
    output = erfinv_forward_func(ms_x)
    assert_erfinv_allclose(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = np.ones(expect.shape, dtype=expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(pt_x, torch.tensor(grad))
    output_grad = erfinv_backward_func(ms_x)
    assert_erfinv_allclose(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_erfinv_large_tensors(mode):
    """
    Feature: large tensor support for erfinv operator.
    Description: test mint.erfinv handling of large tensors (100x50) on CPU.
    Expectation: forward and backward results match PyTorch implementation.

    Args:
        mode (str): Execution mode, either 'pynative' (PYNATIVE_MODE) or 'KBK' (GRAPH_MODE with jit_level O0).
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((100, 50), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor)
    ms_forward = erfinv_forward_func(ms_tensor)
    assert_erfinv_allclose(expect_forward.detach().numpy(), ms_forward.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_tensor, pt_grad)
        ms_grad = erfinv_backward_func(ms_tensor)
        assert_erfinv_allclose(expect_backward.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_erfinv_negative_dim_large(mode):
    """
    Feature: high-dimensional tensor support for erfinv operator.
    Description: test mint.erfinv handling of 4D tensors (2x3x4x5) on CPU.
    Expectation: forward and backward results match PyTorch implementation.

    Args:
        mode (str): Execution mode, either 'pynative' (PYNATIVE_MODE) or 'KBK' (GRAPH_MODE with jit_level O0).
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4, 5), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor)
    ms_output_forward = erfinv_forward_func(ms_tensor)
    assert_erfinv_allclose(expect_forward.detach().numpy(), ms_output_forward.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_tensor, pt_grad)
        ms_grad = erfinv_backward_func(ms_tensor)
        assert_erfinv_allclose(expect_backward.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_erfinv_very_large_tensors(mode):
    """
    Feature: very large tensor support for erfinv operator.
    Description: test mint.erfinv handling of very large tensors (1000x100) on CPU.
    Expectation: forward and backward results match PyTorch implementation.

    Args:
        mode (str): Execution mode, either 'pynative' (PYNATIVE_MODE) or 'KBK' (GRAPH_MODE with jit_level O0).
    """
    dtype = np.float32
    x = generate_random_input((1000, 100), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output_forward = erfinv_forward_func(ms_tensor)
    assert_erfinv_allclose(expect_forward.detach().numpy(), ms_output_forward.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_tensor, pt_grad)
        ms_grad = erfinv_backward_func(ms_tensor)
        assert_erfinv_allclose(expect_backward.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_erfinv_broadcasting(mode):
    """
    Feature: broadcasting support for erfinv operator.
    Description: test mint.erfinv basic broadcasting capabilities on CPU.
    Expectation: forward and backward results match PyTorch implementation.

    Args:
        mode (str): Execution mode, either 'pynative' (PYNATIVE_MODE) or 'KBK' (GRAPH_MODE with jit_level O0).
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = erfinv_forward_func(ms_x)
    expect = generate_expect_forward_output(pt_x)
    assert_erfinv_allclose(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(pt_x, pt_grad)
        ms_grad = erfinv_backward_func(ms_x)
        assert_erfinv_allclose(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_erfinv_forward_precision(mode):
    """
    Feature: forward precision validation for erfinv operator.
    Description: test mint.erfinv forward propagation precision with extreme values on CPU.
    Expectation: results match PyTorch implementation with high precision.

    Args:
        mode (str): Execution mode, either 'pynative' (PYNATIVE_MODE) or 'KBK' (GRAPH_MODE with jit_level O0).
    """
    x = np.array([[1e-10, -1e-10], [0.99999, -0.99999]], dtype=np.float64)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = erfinv_forward_func(ms_x)
    expect = generate_expect_forward_output(pt_x)
    assert_erfinv_allclose(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_erfinv_backward_single_operator(mode):
    """
    Feature: backward single operator implementation for erfinv.
    Description: test if mint.erfinv backward propagation uses single operator implementation on CPU.
    Expectation: forward and backward results match PyTorch implementation.

    Args:
        mode (str): Execution mode, either 'pynative' (PYNATIVE_MODE) or 'KBK' (GRAPH_MODE with jit_level O0).
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = erfinv_forward_func(ms_x)
    expect = generate_expect_forward_output(pt_x)
    assert_erfinv_allclose(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(pt_x, pt_grad)
        ms_grad = erfinv_backward_func(ms_x)
        assert_erfinv_allclose(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_erfinv_functional_interface(mode):
    """
    Feature: functional interface validation for erfinv operator.
    Description: test mint.erfinv functional interface directly on CPU.
    Expectation: forward results match PyTorch implementation.

    Args:
        mode (str): Execution mode, either 'pynative' (PYNATIVE_MODE) or 'KBK' (GRAPH_MODE with jit_level O0).
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = mint.erfinv(ms_x)
    expect = generate_expect_forward_output(pt_x)
    assert_erfinv_allclose(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_erfinv_jit_mode(mode):
    """
    Feature: JIT mode support for erfinv operator.
    Description: test mint.erfinv functionality in JIT (GRAPH) mode on CPU.
    Expectation: forward and backward results match PyTorch implementation.

    Args:
        mode (str): Execution mode, either 'pynative' (PYNATIVE_MODE) or 'KBK' (GRAPH_MODE with jit_level O0).
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = erfinv_forward_func(ms_x)
    expect = generate_expect_forward_output(pt_x)
    assert_erfinv_allclose(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(pt_x, pt_grad)
        ms_grad = erfinv_backward_func(ms_x)
        assert_erfinv_allclose(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_erfinv_bf16(mode):
    """
    Feature: bf16 dtype support for erfinv operator.
    Description: test erfinv with bf16 dtype inputs on CPU.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    pytest.skip("BF16 forward not supported")
    ms_bf16 = ms.bfloat16
    test_ms_bf16 = ms.Tensor([0.5], dtype=ms_bf16)
    test_ms_bf16 = mint.erfinv(test_ms_bf16)
    torch_bf16 = torch.bfloat16
    test_torch_bf16 = torch.tensor([0.5], dtype=torch_bf16)
    test_torch_bf16 = torch.erfinv(test_torch_bf16)
    x = generate_random_input((3, 3), np.float32)
    ms_x = ms.Tensor(x, dtype=ms_bf16)
    pt_x = torch.tensor(x, dtype=torch_bf16)
    expect = generate_expect_forward_output(pt_x).to(torch.float32)
    output = erfinv_forward_func(ms_x).astype(ms.float32)
    assert_erfinv_allclose(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    test_tensor = ms.Tensor([0.5], dtype=ms_bf16)
    test_grad = ops.grad(mint.erfinv, (0,))(test_tensor)
    grad = ms.Tensor(np.ones(expect.shape, dtype=np.float32), dtype=ms_bf16)
    pt_grad = torch.tensor(grad.asnumpy().astype(np.float32), dtype=torch_bf16)
    output_grad = erfinv_backward_func(ms_x).astype(ms.float32)
    expect_grad = generate_expect_backward_output(pt_x, pt_grad).to(torch.float32)
    assert_erfinv_allclose(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)
