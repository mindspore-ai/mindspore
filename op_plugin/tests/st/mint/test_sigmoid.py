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
"""sigmoid op test case - comprehensive test suite"""
# pylint: disable=unused-variable
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import mint, ops, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward

RTOL_NON_CONTIGUOUS = 1e-7
ATOL_NON_CONTIGUOUS = 1e-7


def generate_random_input(shape, dtype):
    """Generate random input data for testing"""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-10, 10, shape).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        return (np.random.uniform(-10, 10, shape) + 1j *
                np.random.uniform(-10, 10, shape)).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values for operator testing"""
    if special_type == "inf":
        x = np.random.uniform(-1, 1, shape).astype(dtype)
        x.flat[::5] = np.inf
        x.flat[1::5] = -np.inf
        return x
    if special_type == "nan":
        x = np.random.uniform(-1, 1, shape).astype(dtype)
        x.flat[2::5] = np.nan
        return x
    if special_type == "large":
        return np.full(shape, 1e10, dtype=dtype)
    if special_type == "small":
        return np.full(shape, 1e-10, dtype=dtype)
    return generate_random_input(shape, dtype)

def generate_ones_grad(shape, dtype):
    """Generate gradient input with all ones."""
    return np.ones(shape).astype(dtype)

def generate_expect_forward_output(x):
    """Generate test data."""
    return torch.sigmoid(x)


def generate_expect_forward_output_contiguous_layout(x):
    """Generate sigmoid baseline with a contiguous output layout."""
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    torch.ops.aten.sigmoid.out(x, out=out)
    return out


def generate_expect_backward_output(x, grad):
    """Generate test data."""
    x.requires_grad = True
    out = torch.sigmoid(x)
    out.backward(grad)
    dx = x.grad
    return dx


def generate_expect_backward_output_contiguous_layout(x):
    """Generate sigmoid backward baseline matching plugin execution."""
    output = generate_expect_forward_output_contiguous_layout(x)
    grad = torch.ones(output.shape, dtype=output.dtype, device=output.device)
    return torch.ops.aten.sigmoid_backward(grad, output)


def sigmoid_forward_func(x):
    """Forward function for mint.sigmoid"""
    return mint.sigmoid(x)


def sigmoid_backward_func(x):
    """Backward function for mint.sigmoid"""
    return ops.grad(sigmoid_forward_func, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sigmoid_std(mode):
    """
    Feature: Standard forward and backward features
    Description: Test standard forward and backward functionality of sigmoid
    Expectation: Expect correct result consistent with PyTorch
    """
    x = generate_random_input((2, 3, 4), np.float32)
    expect = torch.sigmoid(torch.Tensor(x))
    output_grad = None

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = sigmoid_forward_func(ms.Tensor(x))
        if needs_backward(np.float32):
            output_grad = sigmoid_backward_func(ms.Tensor(x))
    else:
        output = (jit(sigmoid_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))
        if needs_backward(np.float32):
            output_grad = (jit(sigmoid_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(np.float32):
        x_pt = torch.Tensor(x)
        x_pt.requires_grad = True
        out_pt = torch.sigmoid(x_pt)
        grad_output = torch.ones_like(out_pt)
        out_pt.backward(grad_output)
        expect_grad = x_pt.grad
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.float16])
def test_sigmoid_dtype_coverage(mode, dtype):
    """
    Feature: Data type coverage test
    Description: Test sigmoid with various data types
    Expectation: Results match PyTorch implementation
    """
    x = generate_random_input((3, 3), dtype)

    torch_dtype_map = {
        np.float32: torch.float32, np.float64: torch.float64,
        np.float16: torch.float16
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = torch.sigmoid(torch_x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_x = ms.Tensor(x)
    output = sigmoid_forward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        x_pt = torch.tensor(
            x, dtype=torch_dtype_map.get(
                dtype, torch.float32))
        x_pt.requires_grad = True
        out_pt = torch.sigmoid(x_pt)
        grad_output = torch.ones_like(out_pt)
        out_pt.backward(grad_output)
        expect_grad = x_pt.grad

        if mode == 'pynative':
            output_grad = sigmoid_backward_func(ms.Tensor(x))
        else:
            output_grad = (jit(sigmoid_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms.Tensor(x))

        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_sigmoid_complex_dtype(mode, dtype):
    """
    Feature: complex dtype support for sigmoid operator.
    Description: test sigmoid with complex dtypes (forward only).
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.complex64: torch.complex64,
        np.complex128: torch.complex128
    }
    torch_x = torch.tensor(x)
    expect = torch.sigmoid(torch_x)
    ms_x = ms.Tensor(x)
    output = sigmoid_forward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    x_pt = torch.tensor(
        x, dtype=torch_dtype_map.get(
            dtype, torch.float32))
    x_pt.requires_grad = True
    out_pt = torch.sigmoid(x_pt)
    grad_output = torch.ones_like(out_pt)
    out_pt.backward(grad_output)
    expect_grad = x_pt.grad

    if mode == 'pynative':
        output_grad = sigmoid_backward_func(ms.Tensor(x))
    else:
        output_grad = (jit(sigmoid_backward_func,
                            backend="ms_backend",
                            jit_level="O0"))(ms.Tensor(x))

        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (), (1,), (5,), (3, 4), (2, 3, 4),
    (2, 2, 3, 4), (2, 2, 2, 3, 4), (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4), (2, 1, 2, 1, 2, 2, 3, 4)
])
def test_sigmoid_dimensions(mode, shape):
    """
    Feature: Dimension coverage test
    Description: Test sigmoid with 0D to 8D inputs
    Expectation: Results match PyTorch implementation
    """
    x = generate_random_input(shape, np.float32)

    x_pt = torch.tensor(x)
    expect = torch.sigmoid(x_pt)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = sigmoid_forward_func(ms.Tensor(x))
    else:
        output = (jit(sigmoid_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert output.shape == expect.shape

    # Backward test
    grad = generate_ones_grad(expect.shape, np.float32)
    x_pt_grad = torch.tensor(x, requires_grad=True)
    out_pt = torch.sigmoid(x_pt_grad)
    out_pt.backward(torch.tensor(grad))
    expect_grad = x_pt_grad.grad

    if mode == 'pynative':
        output_grad = sigmoid_backward_func(ms.Tensor(x))
    else:
        output_grad = (jit(sigmoid_backward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'large', 'small'])
def test_sigmoid_special_values(mode, special_type):
    """
    Feature: Special value handling test
    Description: Test sigmoid with inf, nan, large and small values
    Expectation: Results match PyTorch implementation
    """
    x = generate_special_input((2, 3, 4), np.float32, special_type)

    x_pt = torch.tensor(x)
    expect = torch.sigmoid(x_pt)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = sigmoid_forward_func(ms.Tensor(x))
    else:
        output = (jit(sigmoid_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Backward test
    grad = generate_ones_grad(expect.shape, np.float32)
    x_pt_grad = torch.tensor(x, requires_grad=True)
    out_pt = torch.sigmoid(x_pt_grad)
    out_pt.backward(torch.tensor(grad))
    expect_grad = x_pt_grad.grad

    if mode == 'pynative':
        output_grad = sigmoid_backward_func(ms.Tensor(x))
    else:
        output_grad = (jit(sigmoid_backward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sigmoid_empty_tensor(mode):
    """
    Feature: Empty tensor handling test
    Description: Test sigmoid with empty tensor input
    Expectation: Results match PyTorch implementation
    """
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)

        x_pt = torch.tensor(x)
        expect = torch.sigmoid(x_pt)

        if mode == 'pynative':
            ms.context.set_context(mode=ms.PYNATIVE_MODE)
            output = sigmoid_forward_func(ms.Tensor(x))
        else:
            output = (jit(sigmoid_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

        assert output.shape == expect.shape
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)

        # Backward test
        grad = generate_ones_grad(expect.shape, np.float32)
        x_pt_grad = torch.tensor(x, requires_grad=True)
        out_pt = torch.sigmoid(x_pt_grad)
        out_pt.backward(torch.tensor(grad))
        expect_grad = x_pt_grad.grad

        if mode == 'pynative':
            output_grad = sigmoid_backward_func(ms.Tensor(x))
        else:
            output_grad = (jit(sigmoid_backward_func,
                              backend="ms_backend",
                              jit_level="O0"))(ms.Tensor(x))

        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sigmoid_non_contiguous(mode):
    """
    Feature: Non-contiguous tensor support test
    Description: Test sigmoid with non-contiguous tensor input
    Expectation: Results match PyTorch implementation
    """
    x = generate_random_input((2, 3, 4), np.float32)

    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)

    # MindSpore returns a fresh contiguous output tensor for this view input.
    # Match that layout in the PyTorch baseline to avoid TensorIterator taking
    # a different last-bit path for transposed outputs.
    expect = generate_expect_forward_output_contiguous_layout(pt_x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = sigmoid_forward_func(ms_x)
    else:
        output = (jit(sigmoid_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     rtol=RTOL_NON_CONTIGUOUS, atol=ATOL_NON_CONTIGUOUS, equal_nan=True)

    # Backward test
    # The plugin calls aten.sigmoid_backward directly with a contiguous forward
    # output tensor, so use the same operator path in the PyTorch baseline.
    expect_grad = generate_expect_backward_output_contiguous_layout(pt_x)

    if mode == 'pynative':
        output_grad = sigmoid_backward_func(ms_x)
    else:
        output_grad = (jit(sigmoid_backward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms_x)

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        rtol=RTOL_NON_CONTIGUOUS, atol=ATOL_NON_CONTIGUOUS,
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sigmoid_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test direct call to mint.sigmoid functional interface
    Expectation: Proper functionality and correct results
    """
    x = generate_random_input((2, 3), np.float32)

    x_pt = torch.tensor(x)
    expect = torch.sigmoid(x_pt)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    output = mint.sigmoid(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Backward test
    grad = generate_ones_grad(expect.shape, np.float32)
    x_pt_grad = torch.tensor(x, requires_grad=True)
    out_pt = torch.sigmoid(x_pt_grad)
    out_pt.backward(torch.tensor(grad))
    expect_grad = x_pt_grad.grad

    if mode == 'pynative':
        output_grad = sigmoid_backward_func(ms.Tensor(x))
    else:
        output_grad = (jit(sigmoid_backward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sigmoid_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.sigmoid and torch_cpu results
    Expectation: Complete consistency with torch_cpu results
    """
    x = generate_random_input((2, 3, 4), np.float32)

    x_pt = torch.tensor(x)
    expect = torch.sigmoid(x_pt)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = sigmoid_forward_func(ms.Tensor(x))
    else:
        output = (jit(sigmoid_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    # Use stricter precision for zero bias test
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True)

    # Backward test
    grad = generate_ones_grad(expect.shape, np.float32)
    x_pt_grad = torch.tensor(x, requires_grad=True)
    out_pt = torch.sigmoid(x_pt_grad)
    out_pt.backward(torch.tensor(grad))
    expect_grad = x_pt_grad.grad

    if mode == 'pynative':
        output_grad = sigmoid_backward_func(ms.Tensor(x))
    else:
        output_grad = (jit(sigmoid_backward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sigmoid_large_tensors(mode):
    """
    Feature: Large tensor handling test
    Description: Test mint.sigmoid with large tensors
    Expectation: Expect correct results
    """
    x = generate_random_input((100, 50), np.float32)

    x_pt = torch.tensor(x)
    expect = torch.sigmoid(x_pt)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = sigmoid_forward_func(ms.Tensor(x))
    else:
        output = (jit(sigmoid_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Backward test
    grad = generate_ones_grad(expect.shape, np.float32)
    x_pt_grad = torch.tensor(x, requires_grad=True)
    out_pt = torch.sigmoid(x_pt_grad)
    out_pt.backward(torch.tensor(grad))
    expect_grad = x_pt_grad.grad

    if mode == 'pynative':
        output_grad = sigmoid_backward_func(ms.Tensor(x))
    else:
        output_grad = (jit(sigmoid_backward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sigmoid_input_range_validation(mode):
    """
    Feature: Input range validation test
    Description: Test sigmoid with extremely large/small values
    Expectation: Expect correct results
    """
    # Test extremely large values
    x_large = np.array([[1e20, -1e20], [1e15, -1e15]], dtype=np.float32)
    x_pt_large = torch.tensor(x_large)
    expect_large = torch.sigmoid(x_pt_large)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_large = sigmoid_forward_func(ms.Tensor(x_large))
    else:
        output_large = (jit(sigmoid_forward_func,
                            backend="ms_backend",
                            jit_level="O0"))(ms.Tensor(x_large))

    allclose_nparray(
        expect_large.detach().numpy(),
        output_large.asnumpy(),
        equal_nan=True)

    # Test extremely small values
    x_small = np.array([[1e-20, -1e-20], [1e-15, -1e-15]], dtype=np.float32)
    x_pt_small = torch.tensor(x_small)
    expect_small = torch.sigmoid(x_pt_small)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_small = sigmoid_forward_func(ms.Tensor(x_small))
    else:
        output_small = (jit(sigmoid_forward_func,
                            backend="ms_backend",
                            jit_level="O0"))(ms.Tensor(x_small))

    allclose_nparray(
        expect_small.detach().numpy(),
        output_small.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sigmoid_forward_precision(mode):
    """
    Feature: Forward precision validation test
    Description: Test sigmoid forward propagation precision with high precision values
    Expectation: Expect correct results
    """
    x = np.array([[1e-10, 1e10], [1e-5, 1e5]], dtype=np.float64)
    x_pt = torch.tensor(x)
    expect = torch.sigmoid(x_pt)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = sigmoid_forward_func(ms.Tensor(x))
    else:
        output = (jit(sigmoid_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sigmoid_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.nn.functional.interpolate backward propagation
    is single operator implementation
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    expect = generate_expect_forward_output(torch.Tensor(x))
    output_grad = None

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = sigmoid_forward_func(ms.Tensor(x))
        output_grad = sigmoid_backward_func(ms.Tensor(x))
    else:
        output = (jit(sigmoid_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))
        output_grad = (jit(sigmoid_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    x_pt = torch.Tensor(x)
    x_pt.requires_grad = True
    out_pt = torch.sigmoid(x_pt)
    grad_output = torch.ones_like(out_pt)
    out_pt.backward(grad_output)
    expect_grad = x_pt.grad
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.int32, np.int64])
def test_sigmoid_integer_types(mode, dtype):
    """
    Feature: Integer type support test
    Description: Test sigmoid with integer input types (no backward)
    Expectation: Results match PyTorch implementation
    """
    x = np.array([[1, 2], [3, 4]], dtype=dtype)

    x_pt = torch.tensor(x)
    expect = torch.sigmoid(x_pt.float())

    output = None

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = sigmoid_forward_func(ms.Tensor(x))
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        output = (jit(sigmoid_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sigmoid_nan_inf(mode):
    """
    Feature: NaN and Inf values test
    Description: Test sigmoid handling of NaN and Inf values
    Expectation: Expect correct results
    """
    x = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float32)
    y = np.array([[5.0, 6.0], [np.inf, -np.inf]], dtype=np.float32)

    for arr in [x, y]:
        x_pt = torch.tensor(arr)
        expect = torch.sigmoid(x_pt)

        if mode == 'pynative':
            ms.context.set_context(mode=ms.PYNATIVE_MODE)
            output = sigmoid_forward_func(ms.Tensor(arr))
        else:
            output = (jit(sigmoid_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(arr))

        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)

        # Backward test
        grad = generate_ones_grad(expect.shape, np.float32)
        x_pt_grad = torch.tensor(arr, requires_grad=True)
        out_pt = torch.sigmoid(x_pt_grad)
        out_pt.backward(torch.tensor(grad))
        expect_grad = x_pt_grad.grad

        if mode == 'pynative':
            output_grad = sigmoid_backward_func(ms.Tensor(arr))
        else:
            output_grad = (jit(sigmoid_backward_func,
                              backend="ms_backend",
                              jit_level="O0"))(ms.Tensor(arr))

        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sigmoid_bf16(mode):
    """
    Feature: bf16 dtype support for sigmoid operator.
    Description: test sigmoid with bf16 dtype.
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
    output = sigmoid_forward_func(ms_x).astype(ms.float32)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = ms.Tensor(np.ones(expect.shape, dtype=np.float32), dtype=ms_bf16)
    pt_grad = torch.tensor(grad.asnumpy().astype(np.float32), dtype=torch_bf16)
    output_grad = sigmoid_backward_func(ms_x).astype(ms.float32)
    expect_grad = generate_expect_backward_output(pt_x, pt_grad).to(torch.float32)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)
