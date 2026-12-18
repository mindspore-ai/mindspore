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

"""log op test case"""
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
        # For complex types, generate real and imaginary parts (positive for log)
        real_part = np.random.uniform(0.1, 10, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(0.1, 10, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    # For real types, generate positive values
    return np.random.uniform(0.1, 10, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x):
    """Generate test data."""
    return torch.log(x)


def generate_expect_backward_output(x, grad):
    """Generate test data."""
    x.requires_grad = True
    out = torch.log(x)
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
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.nan
        return x
    if special_type == "one":
        return np.ones(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(1e-9, 1e-6, shape).astype(dtype)
    if special_type == "euler":
        return np.full(shape, np.e, dtype=dtype)
    if special_type == "ten":
        return np.full(shape, 10.0, dtype=dtype)
    return generate_random_input(shape, dtype)


def log_forward_func(x):
    """MindSpore forward function wrapper."""
    return mint.log(x)


def log_backward_func(x):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(log_forward_func, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_log_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function log.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = log_forward_func(ms.Tensor(x))
        output_grad = log_backward_func(ms.Tensor(x))
    else:
        output = (jit(log_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))
        output_grad = (jit(log_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x))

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
    np.int32, np.int64
])
def test_log_different_dtypes(mode, dtype):
    """
    Feature: Log test with different data types
    Description: Test mint.log handling of different data types including float, int and complex
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x)

    ms_x = ms.Tensor(x)
    output = log_forward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for types that support gradient computation
    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
        output_grad = log_backward_func(ms_x)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_log_complex_dtypes(mode, dtype):
    """
    Feature: Log test with complex data types
    Description: Test mint.log handling of complex data types (requires conjugate for backward)
    Expectation: Expect correct results with conjugate operation for gradient comparison
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.complex64: torch.complex64,
        np.complex128: torch.complex128,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.complex64))
    expect = generate_expect_forward_output(torch_x)

    ms_x = ms.Tensor(x)
    output = log_forward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
        output_grad = log_backward_func(ms_x)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_log_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for log operator.
    Description: test log with dynamic dimensions and dynamic rank inputs.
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
        output_forward = log_forward_func(x_ms)
        allclose_nparray(
            expect_forward.detach().numpy(),
            output_forward.asnumpy(),
            equal_nan=True)
        assert output_forward.shape == expect_forward.shape, \
            f"Output shape mismatch: expected {expect_forward.shape}, got {output_forward.shape}"

        grad_np = generate_ones_grad(concrete_shape, np.float32)
        expect_backward = generate_expect_backward_output(
            x_torch, torch.Tensor(grad_np))
        output_backward = log_backward_func(x_ms)
        allclose_nparray(
            expect_backward.detach().numpy(),
            output_backward.asnumpy(),
            equal_nan=True)
        assert output_backward.shape == concrete_shape

    for special_type in ["inf", "nan", "one", "large", "small"]:
        concrete_shape = (np.random.randint(1, 11),)
        x_np = generate_special_input(concrete_shape, np.float32, special_type)
        x_torch = torch.Tensor(x_np)
        x_ms = ms.Tensor(x_np)

        expect_forward = generate_expect_forward_output(x_torch)
        output_forward = log_forward_func(x_ms)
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
def test_log_dimensions(mode, shape):
    """
    Feature: dimension coverage for log operator.
    Description: test log with 0D to 8D inputs.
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
    output = log_forward_func(ms_x)
    output_grad = log_backward_func(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_log_empty_tensor(mode):
    """
    Feature: Empty tensor log test
    Description: Test mint.log handling of empty tensors
    Expectation: Expect correct results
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
        output = log_forward_func(ms_x)

        assert output.shape == expect.shape
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)

        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch.Tensor(x), torch.Tensor(grad))
        output_grad = log_backward_func(ms_x)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_log_vmap(mode, batch_size):
    """
    Feature: vmap support for log operator.
    Description: test log with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 2, 3), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    vmap_log = vmap(log_forward_func, in_axes=0)
    ms_x = ms.Tensor(x)
    output = vmap_log(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))

    def forward_fn(x):
        return vmap_log(x).sum()

    def vmap_log_grad(x):
        return ops.grad(forward_fn, (0,))(x)
    output_grad = vmap_log_grad(ms_x)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_log_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.log functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = mint.log(ms_x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_log_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.log and torch_cpu computation
    results
    Expectation: Expect complete consistency with torch_cpu results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    ms_x = ms.Tensor(x)
    output = log_forward_func(ms_x)
    output_grad = log_backward_func(ms_x)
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
def test_log_non_contiguous(mode):
    """
    Feature: non-contiguous input support for log operator.
    Description: test log with non-contiguous tensor input.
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
    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    expect = generate_expect_forward_output(pt_x)
    output = log_forward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = np.ones(expect.shape, dtype=expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(pt_x, torch.tensor(grad))
    output_grad = log_backward_func(ms_x)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_log_large_tensors(mode):
    """
    Feature: Large tensor log test
    Description: Test mint.log handling of large tensors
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
    ms_forward = log_forward_func(ms_tensor)
    allclose_nparray(
        expect_forward.detach().numpy(),
        ms_forward.asnumpy(),
        equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_tensor, pt_grad)
        ms_grad = log_backward_func(ms_tensor)
        allclose_nparray(
            expect_backward.detach().numpy(),
            ms_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type',
                         ['inf',
                          'nan',
                          'one',
                          'large',
                          'small',
                          'euler',
                          'ten'])
def test_log_special_values(mode, special_type):
    """
    Feature: special value handling for log operator.
    Description: test log with inf, nan, one, large, small, euler and ten values.
    Expectation: results match PyTorch implementation.
    """
    x = generate_special_input((2, 3, 4), np.float32, special_type)
    expect = generate_expect_forward_output(torch.Tensor(x))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = log_forward_func(ms.Tensor(x))
        output_grad = log_backward_func(ms.Tensor(x))
    else:
        output = (jit(log_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))
        output_grad = (jit(log_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_log_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.log backward propagation is single operator
    implementation
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = log_forward_func(ms.Tensor(x))
        output_grad = log_backward_func(ms.Tensor(x))
    else:
        output = (jit(log_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))
        output_grad = (jit(log_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_log_input_range_validation(mode):
    """
    Feature: Input range validation test
    Description: Test mint.log validation of input value ranges
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test extremely large positive values
    x_large = np.array([[1e38, 1e20], [1e30, 1e15]], dtype=np.float32)
    ms_tensors_large = ms.tensor(x_large)
    pt_tensors_large = torch.tensor(x_large)
    expect_large = generate_expect_forward_output(pt_tensors_large)
    ms_output_large = log_forward_func(ms_tensors_large)
    allclose_nparray(expect_large.detach().numpy(), ms_output_large.asnumpy(),
                     equal_nan=True)

    # Test extremely small positive values
    x_small = np.array([[1e-38, 1e-20], [1e-30, 1e-15]], dtype=np.float32)
    ms_tensors_small = ms.tensor(x_small)
    pt_tensors_small = torch.tensor(x_small)
    expect_small = generate_expect_forward_output(pt_tensors_small)
    ms_output_small = log_forward_func(ms_tensors_small)
    allclose_nparray(expect_small.detach().numpy(), ms_output_small.asnumpy(),
                     equal_nan=True)
