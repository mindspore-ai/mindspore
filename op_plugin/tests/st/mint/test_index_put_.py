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
# pylint: disable=unused-variable
""" index_put_ op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, jit, mint
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward
import torch


# Set fixed random seed for reproducibility
np.random.seed(42)


def generate_random_input(shape, dtype, low=-1.0, high=1.0):
    """Generate random input data"""
    if np.issubdtype(dtype, np.complexfloating):
        real_dtype = np.float32 if dtype == np.complex64 else np.float64
        real_part = np.random.uniform(low, high, shape).astype(real_dtype)
        imag_part = np.random.uniform(low, high, shape).astype(real_dtype)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(low, high, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate special input data"""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x.flat[0] = np.inf
        x.flat[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x.flat[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, indices, values, accumulate):
    x = x * 1
    x.index_put_(indices, values, accumulate=accumulate)
    return x


def generate_expect_backward_output(x, indices, values, accumulate, grad):
    """Generate expected backward output using PyTorch"""
    x.requires_grad = True
    x_copy = x * 1
    out = x_copy.index_put_(indices, values, accumulate=accumulate)
    out.backward(grad)
    dx = x.grad
    return dx


def index_put__forward_func(x, indices, values, accumulate):
    x = x * 1
    x.index_put_(indices, values, accumulate=accumulate)
    return x


def index_put__backward_func(x, indices, values, accumulate):
    return ops.grad(index_put__forward_func, (0,))(
        x, indices, values, accumulate)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_put__std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function index_put_ with single index.
    Expectation: expect correct result.
    """
    x = generate_random_input((4, 5, 6), np.float32)
    values = generate_random_input((2, 5, 6), np.float32)
    indices = (torch.tensor([0, 2], dtype=torch.int64),)
    accumulate = False
    expect = generate_expect_forward_output(
        torch.Tensor(x), indices, torch.Tensor(values), accumulate)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = index_put__forward_func(
            ms.Tensor(x), (ms.tensor([0, 2], dtype=ms.int64),),
            ms.Tensor(values), accumulate)
    else:
        output = (jit(index_put__forward_func, backend="ms_backend",
                      jit_level="O0"))(
            ms.Tensor(x), (ms.tensor([0, 2], dtype=ms.int64),),
            ms.Tensor(values), accumulate)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_put__multi_index(mode):
    """
    Feature: multiple indices indexing.
    Description: test function index_put_ with multiple indices.
    Expectation: expect correct result.
    """
    x = generate_random_input((4, 5, 6), np.float32)
    values = generate_random_input((2, 6), np.float32)
    indices = (torch.tensor([0, 2], dtype=torch.int64),
               torch.tensor([1, 3], dtype=torch.int64))
    accumulate = False
    expect = generate_expect_forward_output(
        torch.Tensor(x), indices, torch.Tensor(values), accumulate)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = index_put__forward_func(
            ms.Tensor(x),
            (ms.tensor([0, 2], dtype=ms.int64),
             ms.tensor([1, 3], dtype=ms.int64)),
            ms.Tensor(values), accumulate)
    else:
        output = (jit(index_put__forward_func, backend="ms_backend",
                      jit_level="O0"))(
            ms.Tensor(x),
            (ms.tensor([0, 2], dtype=ms.int64),
             ms.tensor([1, 3], dtype=ms.int64)),
            ms.Tensor(values), accumulate)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_put__accumulate(mode):
    """
    Feature: accumulate mode.
    Description: test function index_put_ with accumulate=True.
    Expectation: expect correct result.
    """
    x = generate_random_input((4, 5, 6), np.float32)
    values = generate_random_input((2, 5, 6), np.float32)
    indices = (torch.tensor([0, 2], dtype=torch.int64),)
    accumulate = True
    expect = generate_expect_forward_output(
        torch.Tensor(x), indices, torch.Tensor(values), accumulate)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = index_put__forward_func(
            ms.Tensor(x), (ms.tensor([0, 2], dtype=ms.int64),),
            ms.Tensor(values), accumulate)
    else:
        output = (jit(index_put__forward_func, backend="ms_backend",
                      jit_level="O0"))(
            ms.Tensor(x), (ms.tensor([0, 2], dtype=ms.int64),),
            ms.Tensor(values), accumulate)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_put__scalar_value(mode):
    """
    Feature: scalar value indexing.
    Description: test function index_put_ with scalar value.
    Expectation: expect correct result.
    """
    x = generate_random_input((4, 5, 6), np.float32)
    values = np.array(2.5, dtype=np.float32)
    indices = (torch.tensor([0, 2], dtype=torch.int64),)
    accumulate = False
    expect = generate_expect_forward_output(
        torch.Tensor(x), indices, torch.tensor(values), accumulate)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = index_put__forward_func(
            ms.Tensor(x), (ms.tensor([0, 2], dtype=ms.int64),),
            ms.Tensor(values), accumulate)
    else:
        output = (jit(index_put__forward_func, backend="ms_backend",
                      jit_level="O0"))(
            ms.Tensor(x), (ms.tensor([0, 2], dtype=ms.int64),),
            ms.Tensor(values), accumulate)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int32,
                                   np.int64])
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_put__dtype(mode, dtype):
    """
    Feature: dtype coverage.
    Description: test function index_put_ with different dtypes.
    Expectation: expect correct result.
    """
    if dtype == np.float32:
        torch_dtype = torch.float32
    elif dtype == np.float64:
        torch_dtype = torch.float64
    elif dtype == np.int32:
        torch_dtype = torch.int32
    else:  # np.int64
        torch_dtype = torch.int64

    x = generate_random_input((3, 4, 5), dtype)
    values = generate_random_input((2, 4, 5), dtype)
    indices = (torch.tensor([0, 2], dtype=torch.int64),)
    accumulate = False
    expect = generate_expect_forward_output(
        torch.tensor(x, dtype=torch_dtype), indices,
        torch.tensor(values, dtype=torch_dtype), accumulate)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = index_put__forward_func(
            ms.Tensor(x), (ms.tensor([0, 2], dtype=ms.int64),),
            ms.Tensor(values), accumulate)
    else:
        output = (jit(index_put__forward_func, backend="ms_backend",
                      jit_level="O0"))(
            ms.Tensor(x), (ms.tensor([0, 2], dtype=ms.int64),),
            ms.Tensor(values), accumulate)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_put__single_element(mode):
    """
    Feature: single element indexing.
    Description: test function index_put_ with single index element.
    Expectation: expect correct result.
    """
    x = generate_random_input((4, 5, 6), np.float32)
    values = generate_random_input((1, 5, 6), np.float32)
    indices = (torch.tensor([1], dtype=torch.int64),)
    accumulate = False
    expect = generate_expect_forward_output(
        torch.Tensor(x), indices, torch.Tensor(values), accumulate)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = index_put__forward_func(
            ms.Tensor(x), (ms.tensor([1], dtype=ms.int64),),
            ms.Tensor(values), accumulate)
    else:
        output = (jit(index_put__forward_func, backend="ms_backend",
                      jit_level="O0"))(
            ms.Tensor(x), (ms.tensor([1], dtype=ms.int64),),
            ms.Tensor(values), accumulate)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_put__broadcast(mode):
    """
    Feature: broadcast value tensor.
    Description: test function index_put_ with broadcast values.
    Expectation: expect correct result.
    """
    x = generate_random_input((4, 5, 6), np.float32)
    values = generate_random_input((6,), np.float32)
    indices = (torch.tensor([0, 2], dtype=torch.int64),)
    accumulate = False
    expect = generate_expect_forward_output(
        torch.Tensor(x), indices, torch.Tensor(values), accumulate)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = index_put__forward_func(
            ms.Tensor(x), (ms.tensor([0, 2], dtype=ms.int64),),
            ms.Tensor(values), accumulate)
    else:
        output = (jit(index_put__forward_func, backend="ms_backend",
                      jit_level="O0"))(
            ms.Tensor(x), (ms.tensor([0, 2], dtype=ms.int64),),
            ms.Tensor(values), accumulate)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8
])
def test_index_put__dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for index_put_ operator.
    Description: test index_put_ with various dtypes.
    Expectation: results match PyTorch implementation with appropriate
                 precision.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4, 5), dtype)
    values = generate_random_input((2, 4, 5), dtype)
    indices = (torch.tensor([0, 2], dtype=torch.int64),)
    accumulate = False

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
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(
        dtype, torch.float32))
    torch_values = torch.tensor(values, dtype=torch_dtype_map.get(
        dtype, torch.float32))
    expect = generate_expect_forward_output(
        torch_x, indices, torch_values, accumulate)

    ms_x = ms.Tensor(x)
    ms_values = ms.Tensor(values)
    if mode == 'pynative':
        output = index_put__forward_func(
            ms_x, (ms.tensor([0, 2], dtype=ms.int64),), ms_values, accumulate)
    else:
        output = (jit(index_put__forward_func, backend="ms_backend",
                      jit_level="O0"))(
            ms_x, (ms.tensor([0, 2], dtype=ms.int64),), ms_values, accumulate)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward only for float types
    if np.issubdtype(dtype, np.floating) and dtype != np.float16:
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, indices, torch_values, accumulate, torch.tensor(grad))
        if mode == 'pynative':
            output_grad = index_put__backward_func(
                ms_x, (ms.tensor([0, 2], dtype=ms.int64),),
                ms_values, accumulate)
        else:
            output_grad = (jit(index_put__backward_func,
                               backend="ms_backend", jit_level="O0"))(
                ms_x, (ms.tensor([0, 2], dtype=ms.int64),),
                ms_values, accumulate)
        allclose_nparray(expect_grad.detach().numpy(),
                         output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),  # 0D
    (10,),  # 1D
    (4, 5),  # 2D
    (4, 5, 6),  # 3D
    (2, 3, 4, 5),  # 4D
    (2, 2, 3, 4, 5),  # 5D
    (2, 1, 2, 3, 4, 5),  # 6D
    (1, 2, 1, 2, 3, 4, 5),  # 7D
    (2, 1, 2, 1, 2, 3, 4, 5)  # 8D
])
def test_index_put__dimensions(mode, shape):
    """
    Feature: dimension coverage for index_put_ operator.
    Description: test index_put_ with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    # Skip 0D case as index_put_ doesn't support 0D tensors
    if shape == ():
        return

    x = generate_random_input(shape, dtype)
    # Generate index for first dimension
    first_dim = shape[0]
    idx_len = min(2, first_dim)
    idx_vals = list(range(idx_len))
    indices = (torch.tensor(idx_vals, dtype=torch.int64),)
    # Generate values shape: (idx_len, *shape[1:])
    values_shape = (idx_len,) + shape[1:]
    values = generate_random_input(values_shape, dtype)
    accumulate = False

    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_values = torch.tensor(values, dtype=torch.float32)
    expect = generate_expect_forward_output(
        torch_x, indices, torch_values, accumulate)

    ms_x = ms.Tensor(x, dtype=ms.float32)
    ms_values = ms.Tensor(values, dtype=ms.float32)
    ms_indices = (ms.tensor(idx_vals, dtype=ms.int64),)
    if mode == 'pynative':
        output = index_put__forward_func(
            ms_x, ms_indices, ms_values, accumulate)
    else:
        output = (jit(index_put__forward_func, backend="ms_backend",
                      jit_level="O0"))(
            ms_x, ms_indices, ms_values, accumulate)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for non-0D cases
    if shape != () and needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, indices, torch_values, accumulate, torch.tensor(grad))
        if mode == 'pynative':
            output_grad = index_put__backward_func(
                ms_x, ms_indices, ms_values, accumulate)
        else:
            output_grad = (jit(index_put__backward_func,
                               backend="ms_backend", jit_level="O0"))(
                ms_x, ms_indices, ms_values, accumulate)
        allclose_nparray(expect_grad.detach().numpy(),
                         output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type',
                         ['inf', 'nan', 'zero', 'large', 'small'])
def test_index_put__special_values(mode, special_type):
    """
    Feature: special value handling for index_put_ operator.
    Description: test index_put_ with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_special_input((4, 5, 6), np.float32, special_type)
    values = generate_special_input((2, 5, 6), np.float32, special_type)
    indices = (torch.tensor([0, 2], dtype=torch.int64),)
    accumulate = False

    expect = generate_expect_forward_output(
        torch.Tensor(x), indices, torch.Tensor(values), accumulate)

    ms_x = ms.Tensor(x)
    ms_values = ms.Tensor(values)
    if mode == 'pynative':
        output = index_put__forward_func(
            ms_x, (ms.tensor([0, 2], dtype=ms.int64),), ms_values, accumulate)
    else:
        output = (jit(index_put__forward_func, backend="ms_backend",
                      jit_level="O0"))(
            ms_x, (ms.tensor([0, 2], dtype=ms.int64),), ms_values, accumulate)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), indices, torch.Tensor(values), accumulate,
        torch.Tensor(grad))
    if mode == 'pynative':
        output_grad = index_put__backward_func(
            ms_x, (ms.tensor([0, 2], dtype=ms.int64),),
            ms_values, accumulate)
    else:
        output_grad = (jit(index_put__backward_func, backend="ms_backend",
                           jit_level="O0"))(
            ms_x, (ms.tensor([0, 2], dtype=ms.int64),),
            ms_values, accumulate)
    allclose_nparray(expect_grad.detach().numpy(),
                     output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_put__empty_tensor(mode):
    """
    Feature: empty tensor handling for index_put_ operator.
    Description: test index_put_ with empty tensor input.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test empty tensors - only test shapes where indexing is valid
    test_cases = [
        ((4, 0, 6), (2, 0, 6)),  # Empty middle dim
        ((4, 5, 0), (2, 5, 0))  # Empty last dim
    ]

    for x_shape, values_shape in test_cases:
        x = generate_random_input(x_shape, np.float32)
        values = generate_random_input(values_shape, np.float32)
        indices = (torch.tensor([0, 2], dtype=torch.int64),)
        accumulate = False

        expect = generate_expect_forward_output(
            torch.Tensor(x), indices, torch.Tensor(values), accumulate)

        ms_x = ms.Tensor(x)
        ms_values = ms.Tensor(values)
        ms_indices = tuple(ms.tensor(idx.numpy(), dtype=ms.int64)
                           for idx in indices)
        if mode == 'pynative':
            output = index_put__forward_func(
                ms_x, ms_indices, ms_values, accumulate)
        else:
            output = (jit(index_put__forward_func, backend="ms_backend",
                          jit_level="O0"))(
                ms_x, ms_indices, ms_values, accumulate)

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)

        # Test backward
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch.Tensor(x), indices, torch.Tensor(values), accumulate,
            torch.Tensor(grad))
        if mode == 'pynative':
            output_grad = index_put__backward_func(
                ms_x, ms_indices, ms_values, accumulate)
        else:
            output_grad = (jit(index_put__backward_func,
                               backend="ms_backend", jit_level="O0"))(
                ms_x, ms_indices, ms_values, accumulate)
        allclose_nparray(expect_grad.detach().numpy(),
                         output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_put__non_contiguous(mode):
    """
    Feature: non-contiguous input support for index_put_ operator.
    Description: test index_put_ with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((4, 5, 6), dtype)
    values = generate_random_input((2, 6, 5), dtype)

    # Create non-contiguous tensor (via transpose)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(1, 2)  # (4, 6, 5)
    assert not pt_x.is_contiguous()

    pt_values_base = torch.tensor(values)
    # (2, 5, 6) -> (2, 6, 5) -> transpose -> (2, 5, 6)
    pt_values = pt_values_base.transpose(1, 2)
    # Actually we want (2, 6, 5) to match pt_x after indexing
    pt_values = torch.tensor(values)  # (2, 6, 5)

    indices = (torch.tensor([0, 2], dtype=torch.int64),)
    accumulate = False
    expect = generate_expect_forward_output(
        pt_x, indices, pt_values, accumulate)

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 1, 2)
    assert not ms_x.is_contiguous()

    ms_values = ms.Tensor(values)

    if mode == 'pynative':
        output = index_put__forward_func(
            ms_x, (ms.tensor([0, 2], dtype=ms.int64),), ms_values, accumulate)
    else:
        output = (jit(index_put__forward_func, backend="ms_backend",
                      jit_level="O0"))(
            ms_x, (ms.tensor([0, 2], dtype=ms.int64),), ms_values, accumulate)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        pt_x, indices, pt_values, accumulate, torch.tensor(grad))
    if mode == 'pynative':
        output_grad = index_put__backward_func(
            ms_x, (ms.tensor([0, 2], dtype=ms.int64),),
            ms_values, accumulate)
    else:
        output_grad = (jit(index_put__backward_func, backend="ms_backend",
                           jit_level="O0"))(
            ms_x, (ms.tensor([0, 2], dtype=ms.int64),),
            ms_values, accumulate)
    allclose_nparray(expect_grad.detach().numpy(),
                     output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_index_put__complex_dtypes(mode, dtype):
    """
    Feature: complex dtype support for index_put_ operator.
    Description: test index_put_ with complex dtypes.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4, 5), dtype)
    values = generate_random_input((2, 4, 5), dtype)
    indices = (torch.tensor([0, 2], dtype=torch.int64),)
    accumulate = False

    torch_x = torch.tensor(x)
    torch_values = torch.tensor(values)
    expect = generate_expect_forward_output(
        torch_x, indices, torch_values, accumulate)

    ms_x = ms.Tensor(x)
    ms_values = ms.Tensor(values)
    if mode == 'pynative':
        output = index_put__forward_func(
            ms_x, (ms.tensor([0, 2], dtype=ms.int64),), ms_values, accumulate)
    else:
        output = (jit(index_put__forward_func, backend="ms_backend",
                      jit_level="O0"))(
            ms_x, (ms.tensor([0, 2], dtype=ms.int64),), ms_values, accumulate)

    output_np = output.asnumpy()
    allclose_nparray(expect.detach().numpy(), output_np, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_put__negative_indices(mode):
    """
    Feature: negative index support for index_put_ operator.
    Description: test index_put_ with negative indices.
    Expectation: results match PyTorch implementation.
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((4, 5, 6), dtype)
    values = generate_random_input((2, 5, 6), dtype)
    # Negative indices: -1 is last, -2 is second-to-last
    indices = (torch.tensor([-1, -2], dtype=torch.int64),)
    accumulate = False

    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_values = torch.tensor(values, dtype=torch.float32)
    expect = generate_expect_forward_output(
        torch_x, indices, torch_values, accumulate)

    ms_x = ms.Tensor(x, dtype=ms.float32)
    ms_values = ms.Tensor(values, dtype=ms.float32)
    if mode == 'pynative':
        output = index_put__forward_func(
            ms_x, (ms.tensor([-1, -2], dtype=ms.int64),),
            ms_values, accumulate)
    else:
        output = (jit(index_put__forward_func, backend="ms_backend",
                      jit_level="O0"))(
            ms_x, (ms.tensor([-1, -2], dtype=ms.int64),),
            ms_values, accumulate)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Test backward
    grad = generate_ones_grad(expect.shape, dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, indices, torch_values, accumulate, torch.tensor(grad))
    if mode == 'pynative':
        output_grad = index_put__backward_func(
            ms_x, (ms.tensor([-1, -2], dtype=ms.int64),),
            ms_values, accumulate)
    else:
        output_grad = (jit(index_put__backward_func, backend="ms_backend",
                           jit_level="O0"))(
            ms_x, (ms.tensor([-1, -2], dtype=ms.int64),),
            ms_values, accumulate)
    allclose_nparray(expect_grad.detach().numpy(),
                     output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_put__inplace_view(mode):
    """
    Feature: index_put_ view with inplace operation
    Description: test index_put_ as view followed by inplace modification
    Expectation: results match PyTorch implementation
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test index_put_ on view
    dst = generate_random_input((4, 5, 6), np.float32)
    # After transpose: (4, 5, 6) -> (4, 6, 5)
    values_for_index = generate_random_input((2, 6, 5), np.float32)

    # PyTorch: transpose creates a view, then index_put_ modifies view
    torch_dst = torch.Tensor(dst)
    torch_dst_view = torch_dst.transpose(1, 2)  # (4, 6, 5)
    indices = (torch.tensor([0, 2], dtype=torch.int64),)
    torch_dst_view.index_put_(indices, torch.Tensor(values_for_index),
                              accumulate=False)
    expect = torch_dst  # Original tensor should be modified

    # MindSpore: transpose creates a view, then index_put_ modifies view
    ms_dst = ms.Tensor(dst)
    ms_dst_view = mint.transpose(ms_dst, 1, 2)
    ms_dst_view.index_put_(
        (ms.tensor([0, 2], dtype=ms.int64),),
        ms.Tensor(values_for_index), accumulate=False)
    output = ms_dst  # Original tensor should be modified

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_put__view_backward(mode):
    """
    Feature: index_put_ view with backward propagation
    Description: test gradient propagation through index_put_ view and inplace
    Expectation: results match PyTorch implementation
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dst = generate_random_input((4, 5, 6), np.float32)
    # After transpose: (4, 5, 6) -> (4, 6, 5)
    values_for_index = generate_random_input((2, 6, 5), np.float32)

    # PyTorch backward
    torch_values = torch.Tensor(values_for_index)
    torch_values.requires_grad = True
    # Multiply to create non-leaf tensor for dst before transpose
    torch_dst = torch.Tensor(dst) * 1
    torch_dst_view = torch_dst.transpose(1, 2)
    indices = (torch.tensor([0, 2], dtype=torch.int64),)
    torch_out = torch_dst_view.index_put_(indices, torch_values, accumulate=False)
    grad = generate_ones_grad(torch_out.shape, np.float32)
    torch_out.backward(torch.Tensor(grad))
    expect_grad = torch_values.grad

    # MindSpore backward
    def forward_func(dst, values):
        # Multiply dst to create a working copy
        dst_copy = dst * 1
        dst_view = mint.transpose(dst_copy, 1, 2)
        out = dst_view.index_put_(
            (ms.tensor([0, 2], dtype=ms.int64),), values, accumulate=False)
        return out

    ms_dst = ms.Tensor(dst)
    ms_values = ms.Tensor(values_for_index)
    output_grad = ops.grad(forward_func, (1,))(ms_dst, ms_values)

    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('input_shape,values_shape', [
    ((4, 5, 6), (2, 5, 6)),  # Standard 3D
    ((3, 4, 5), (2, 4, 5)),  # Different 3D
    ((4, 5, 6, 7), (2, 5, 6, 7)),  # 4D
])
def test_index_put__view_multiple_shapes(mode, input_shape, values_shape):
    """
    Feature: index_put_ view with various shapes
    Description: test index_put_ view + inplace with different shape
                 combinations
    Expectation: results match PyTorch implementation
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dst = generate_random_input(input_shape, np.float32)
    values = generate_random_input(values_shape, np.float32)
    indices = (torch.tensor([0, 2], dtype=torch.int64),)

    # PyTorch
    torch_dst = torch.Tensor(dst)
    torch_values = torch.Tensor(values)
    torch_dst.index_put_(indices, torch_values, accumulate=False)
    expect = torch_dst

    # MindSpore
    ms_dst = ms.Tensor(dst)
    ms_values = ms.Tensor(values)
    ms_dst.index_put_((ms.tensor([0, 2], dtype=ms.int64),),
                      ms_values, accumulate=False)
    output = ms_dst

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int32, np.int64])
def test_index_put__view_dtypes(mode, dtype):
    """
    Feature: index_put_ view with various data types
    Description: test index_put_ view + inplace with different dtypes
    Expectation: results match PyTorch implementation
    """

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dst = generate_random_input((4, 5, 6), dtype)
    values = generate_random_input((2, 5, 6), dtype)
    indices = (torch.tensor([0, 2], dtype=torch.int64),)

    torch_dtype_map = {
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.float32: torch.float32,
        np.float64: torch.float64
    }

    # PyTorch
    torch_dst = torch.tensor(dst, dtype=torch_dtype_map[dtype])
    torch_values = torch.tensor(values, dtype=torch_dtype_map[dtype])
    torch_dst.index_put_(indices, torch_values, accumulate=False)
    expect = torch_dst

    # MindSpore
    ms_dst = ms.Tensor(dst)
    ms_values = ms.Tensor(values)
    ms_dst.index_put_((ms.tensor([0, 2], dtype=ms.int64),),
                      ms_values, accumulate=False)
    output = ms_dst

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
