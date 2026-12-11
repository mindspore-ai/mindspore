# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
# pylint: disable=unused-variable
""" inplace_fill op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, jit, mint
import torch
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


# Set fixed random seed for reproducibility
np.random.seed(42)


def generate_random_input(shape, dtype, low=-1.0, high=1.0):
    """Generate random input data"""
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(low, high, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(low, high, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(low, high, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate special input data"""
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
    """Generate gradient input with all ones"""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, value):
    """Generate expected forward output using PyTorch"""
    x = x * 1
    x.fill_(value)
    return x


def generate_expect_backward_output(x, value, grad):
    """Generate expected backward output using PyTorch"""
    x.requires_grad = True
    x_new = x * 1
    out = x_new.fill_(value)
    out.backward(grad)
    return x.grad


def fill_scalar_forward_func(x, value):
    """MindSpore forward function for fill_ with scalar"""
    x = x * 1
    x.fill_(value)
    return x


def fill_scalar_backward_func(x, value):
    """MindSpore backward function for fill_ with scalar"""
    return ops.grad(fill_scalar_forward_func, (0,))(x, value)


def fill_tensor_forward_func(x, value):
    """MindSpore forward function for fill_ with tensor"""
    x = x * 1
    x.fill_(value)
    return x


def fill_tensor_backward_func(x, value):
    """MindSpore backward function for fill_ with tensor"""
    return ops.grad(fill_tensor_forward_func, (0,))(x, value)


def generate_expect_forward_output_tensor(x, value):
    """Generate expected forward output using PyTorch for tensor value"""
    x = x * 1
    x.fill_(value)
    return x


def generate_expect_backward_output_tensor(x, value, grad):
    """Generate expected backward output using PyTorch for tensor value"""
    x.requires_grad = True
    x_new = x * 1
    out = x_new.fill_(value)
    out.backward(grad)
    return x.grad


def get_fill_value(dtype, value_type="scalar"):
    """Get appropriate fill value based on dtype"""
    if value_type == "scalar":
        if dtype in [np.float32, np.float64, np.complex64, np.complex128]:
            return 5.0
        if dtype in [np.int8, np.int16, np.int32, np.int64, np.uint8]:
            return 5
        if dtype == np.bool_:
            return True
        if dtype == np.float16:
            return float(5.0)
        return 5.0

    # fill_ requires 0-dimension value tensor (scalar tensor)
    if dtype in [np.float32, np.float64, np.complex64, np.complex128]:
        return np.array(5.0, dtype=dtype)
    if dtype in [np.int8, np.int16, np.int32, np.int64, np.uint8]:
        return np.array(5, dtype=dtype)
    if dtype == np.bool_:
        return np.array(True, dtype=dtype)
    if dtype == np.float16:
        return np.array(5.0, dtype=dtype)
    return np.array(5.0, dtype=dtype)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fill_scalar_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test standard cases for fill_ with scalar.
    Expectation: expect correct result.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    value = 5.0
    expect = generate_expect_forward_output(torch.Tensor(x), value)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), value, torch.Tensor(grad))

    if mode == 'pynative':
        output = fill_scalar_forward_func(ms.Tensor(x), value)
        output_grad = fill_scalar_backward_func(ms.Tensor(x), value)
    else:
        output = (jit(fill_scalar_forward_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(x), value)
        output_grad = (jit(fill_scalar_backward_func, backend="ms_backend", jit_level="O0"))(ms.Tensor(x), value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.complex64, np.complex128, np.bool_
])
def test_fill_scalar_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for fill_ operator with scalar.
    Description: test fill_ with various dtypes supported by MindSpore fill_ operator.
    Expectation: results match PyTorch implementation with appropriate precision.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((3, 3), dtype)
    value = get_fill_value(dtype, "scalar")
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.complex64: torch.complex64,
        np.complex128: torch.complex128,
        np.bool_: torch.bool
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x, value)
    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        output = fill_scalar_forward_func(ms_x, value)
    else:
        output = (jit(fill_scalar_forward_func, backend="ms_backend", jit_level="O0"))(ms_x, value)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    # Test backward only for float types
    if np.issubdtype(dtype, np.floating) and dtype != np.float16:
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(torch_x, value, torch.Tensor(grad))
        if mode == 'pynative':
            output_grad = fill_scalar_backward_func(ms_x, value)
        else:
            output_grad = (jit(fill_scalar_backward_func, backend="ms_backend", jit_level="O0"))(ms_x, value)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),  # 0D
    (1,),  # 1D
    (2, 3),  # 2D
    (2, 3, 4),  # 3D
    (2, 2, 3, 4),  # 4D
    (2, 2, 2, 3, 4),  # 5D
    (2, 1, 2, 2, 3, 4),  # 6D
    (1, 2, 1, 2, 2, 3, 4),  # 7D
    (2, 1, 2, 1, 2, 2, 3, 4)  # 8D
])
def test_fill_scalar_dimensions(mode, shape):
    """
    Feature: dimension coverage for fill_ operator with scalar.
    Description: test fill_ with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input(shape, dtype)
    value = 5.0
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, value)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, value, torch.Tensor(grad))
    ms_x = ms.Tensor(x, dtype=ms.float32)
    if mode == 'pynative':
        output = fill_scalar_forward_func(ms_x, value)
        output_grad = fill_scalar_backward_func(ms_x, value)
    else:
        output = (jit(fill_scalar_forward_func, backend="ms_backend", jit_level="O0"))(ms_x, value)
        output_grad = (jit(fill_scalar_backward_func, backend="ms_backend", jit_level="O0"))(ms_x, value)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'large', 'small'])
def test_fill_scalar_special_values(mode, special_type):
    """
    Feature: special value handling for fill_ operator with scalar.
    Description: test fill_ with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_special_input((2, 3, 4), np.float32, special_type)
    value = 5.0
    expect = generate_expect_forward_output(torch.Tensor(x), value)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), value, torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        output = fill_scalar_forward_func(ms_x, value)
        output_grad = fill_scalar_backward_func(ms_x, value)
    else:
        output = (jit(fill_scalar_forward_func, backend="ms_backend", jit_level="O0"))(ms_x, value)
        output_grad = (jit(fill_scalar_backward_func, backend="ms_backend", jit_level="O0"))(ms_x, value)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fill_scalar_empty_tensor(mode):
    """
    Feature: empty tensor handling for fill_ operator with scalar.
    Description: test fill_ with empty tensor input.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shapes = [(0,), (2, 0), (0, 3, 4)]
    value = 5.0
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.Tensor(x), value)
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(torch.Tensor(x), value, torch.Tensor(grad))
        ms_x = ms.Tensor(x)
        if mode == 'pynative':
            output = fill_scalar_forward_func(ms_x, value)
            output_grad = fill_scalar_backward_func(ms_x, value)
        else:
            output = (jit(fill_scalar_forward_func, backend="ms_backend", jit_level="O0"))(ms_x, value)
            output_grad = (jit(fill_scalar_backward_func, backend="ms_backend", jit_level="O0"))(ms_x, value)
        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fill_scalar_non_contiguous(mode):
    """
    Feature: non-contiguous input support for fill_ operator with scalar.
    Description: test fill_ with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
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

    value = 5.0
    expect = generate_expect_forward_output(pt_x, value)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(pt_x, value, torch.Tensor(grad))

    ms_x_base = ms.Tensor(x)
    ms_x_contiguous = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x_contiguous.is_contiguous()
    if mode == 'pynative':
        output = fill_scalar_forward_func(ms_x_contiguous, value)
        output_grad = fill_scalar_backward_func(ms_x_contiguous, value)
    else:
        output = (jit(fill_scalar_forward_func, backend="ms_backend", jit_level="O0"))(ms_x_contiguous, value)
        output_grad = (jit(fill_scalar_backward_func, backend="ms_backend", jit_level="O0"))(ms_x_contiguous, value)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fill_scalar_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if ms.Tensor.fill_ backward propagation is single operator implementation
    Expectation: Expect correct results
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    value = 5.0
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    expect = generate_expect_forward_output(pt_x, value)
    if mode == 'pynative':
        ms_output = fill_scalar_forward_func(ms_x, value)
    else:
        ms_output = (jit(fill_scalar_forward_func, backend="ms_backend", jit_level="O0"))(ms_x, value)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(pt_x, value, torch.Tensor(grad))
        if mode == 'pynative':
            ms_grad = fill_scalar_backward_func(ms_x, value)
        else:
            ms_grad = (jit(fill_scalar_backward_func, backend="ms_backend", jit_level="O0"))(ms_x, value)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fill_scalar_forward_precision(mode):
    """
    Feature: Forward precision validation test
    Description: Test ms.Tensor.fill_ forward propagation precision
    Expectation: Expect correct results
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = np.array([[1e-10, -1e10], [1e-5, -1e5]], dtype=np.float64)
    value = 5.0
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    expect = generate_expect_forward_output(pt_x, value)
    if mode == 'pynative':
        ms_output = fill_scalar_forward_func(ms_x, value)
    else:
        ms_output = (jit(fill_scalar_forward_func, backend="ms_backend", jit_level="O0"))(ms_x, value)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_fill_scalar_complex_dtypes(mode, dtype):
    """
    Feature: complex dtype support for fill_ operator with scalar.
    Description: test fill_ with complex dtypes (forward only).
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((3, 3), dtype)
    value = 5.0
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, value)
    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        output = fill_scalar_forward_func(ms_x, value)
    else:
        output = (jit(fill_scalar_forward_func, backend="ms_backend", jit_level="O0"))(ms_x, value)
    output_np = output.asnumpy()
    allclose_nparray(expect.detach().numpy(), output_np, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fill_tensor_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test standard cases for fill_ with tensor.
    Expectation: expect correct result.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    # fill_ requires 0-dimension value tensor (scalar tensor)
    value = np.array(5.0, dtype=np.float32)
    expect = generate_expect_forward_output_tensor(torch.Tensor(x), torch.Tensor(value))
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output_tensor(torch.Tensor(x), torch.Tensor(value), torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    ms_value = ms.Tensor(value)
    if mode == 'pynative':
        output = fill_tensor_forward_func(ms_x, ms_value)
        output_grad = fill_tensor_backward_func(ms_x, ms_value)
    else:
        output = (jit(fill_tensor_forward_func, backend="ms_backend", jit_level="O0"))(ms_x, ms_value)
        output_grad = (jit(fill_tensor_backward_func, backend="ms_backend", jit_level="O0"))(ms_x, ms_value)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.complex64, np.complex128, np.bool_
])
def test_fill_tensor_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for fill_ operator with tensor.
    Description: test fill_ with various dtypes supported by MindSpore fill_ operator.
    Expectation: results match PyTorch implementation with appropriate precision.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((3, 3), dtype)
    value = get_fill_value(dtype, "tensor")
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.complex64: torch.complex64,
        np.complex128: torch.complex128,
        np.bool_: torch.bool
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    torch_value = torch.tensor(
        value, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output_tensor(torch_x, torch_value)
    ms_x = ms.Tensor(x)
    ms_value = ms.Tensor(value)
    if mode == 'pynative':
        output = fill_tensor_forward_func(ms_x, ms_value)
    else:
        output = (jit(fill_tensor_forward_func, backend="ms_backend", jit_level="O0"))(ms_x, ms_value)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    # Test backward only for float types
    if np.issubdtype(dtype, np.floating) and dtype != np.float16:
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output_tensor(torch_x, torch_value, torch.Tensor(grad))
        if mode == 'pynative':
            output_grad = fill_tensor_backward_func(ms_x, ms_value)
        else:
            output_grad = (jit(fill_tensor_backward_func, backend="ms_backend", jit_level="O0"))(ms_x, ms_value)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fill_tensor_empty_tensor(mode):
    """
    Feature: empty tensor handling for fill_ operator with tensor.
    Description: test fill_ with empty tensor input.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        # fill_ requires 0-dimension value tensor (scalar tensor)
        value = np.array(5.0, dtype=np.float32)
        expect = generate_expect_forward_output_tensor(torch.Tensor(x), torch.Tensor(value))
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output_tensor(
            torch.Tensor(x), torch.Tensor(value), torch.Tensor(grad))
        ms_x = ms.Tensor(x)
        ms_value = ms.Tensor(value)
        if mode == 'pynative':
            output = fill_tensor_forward_func(ms_x, ms_value)
            output_grad = fill_tensor_backward_func(ms_x, ms_value)
        else:
            output = (jit(fill_tensor_forward_func, backend="ms_backend", jit_level="O0"))(ms_x, ms_value)
            output_grad = (jit(fill_tensor_backward_func, backend="ms_backend", jit_level="O0"))(ms_x, ms_value)
        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)
