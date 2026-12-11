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
""" index_select op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch

np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, dim, index):
    """Generate test data."""
    return torch.index_select(x, dim, index)


def generate_expect_backward_output(x, dim, index, grad):
    """Generate expected backward output for index_select using PyTorch autograd."""
    if x.is_leaf:
        x_leaf = x
        x_leaf.requires_grad_(True)
    else:
        x_leaf = x.detach().clone().requires_grad_(True)

    if x_leaf.grad is not None:
        x_leaf.grad = None

    out = torch.index_select(x_leaf, dim, index)
    out.backward(grad)
    return x_leaf.grad


def index_select_forward_func(x, dim, index):
    """MindSpore forward function wrapper."""
    return mint.index_select(x, dim, index)


def index_select_backward_func(x, dim, index):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(index_select_forward_func, (0,))(x, dim, index)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_select_std(mode):
    """
    Feature: pyboost function.
    Description: test function index_select.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    dim = 1
    index = [0, 2]
    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_index = torch.tensor(index, dtype=torch.int32)
    expect = generate_expect_forward_output(
        torch_x, dim, torch_index)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = index_select_forward_func(ms.Tensor(x), dim,
                                           ms.Tensor(index, ms.int32))
    else:
        output = jit(index_select_forward_func, backend="ms_backend",
                     jit_level="O0")(
            ms.Tensor(x), dim, ms.Tensor(index, ms.int32))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Backward test
    grad = generate_ones_grad(expect.shape, np.float32)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, dim, torch_index, torch_grad
    )
    if mode == 'pynative':
        output_grad = index_select_backward_func(
            ms.Tensor(x), dim, ms.Tensor(index, ms.int32)
        )
    else:
        output_grad = jit(index_select_backward_func, backend="ms_backend",
                          jit_level="O0")(
            ms.Tensor(x), dim, ms.Tensor(index, ms.int32)
        )
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_index_select_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for index_select operator.
    Description: test index_select with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input((2, 3, 4), dtype)
    dim = 1
    index = [0, 2]
    torch_dtype_map = {np.float16: torch.float16,
                       np.float32: torch.float32,
                       np.float64: torch.float64}
    torch_x = torch.tensor(x,
                           dtype=torch_dtype_map.get(dtype,
                                                     torch.float32))
    torch_index = torch.tensor(index, dtype=torch.int32)
    expect = generate_expect_forward_output(
        torch_x, dim, torch_index)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = index_select_forward_func(ms.Tensor(x), dim,
                                           ms.Tensor(index, ms.int32))
    else:
        output = jit(index_select_forward_func, backend="ms_backend",
                     jit_level="O0")(
            ms.Tensor(x), dim, ms.Tensor(index, ms.int32))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Backward test
    if dtype != np.float16:
        grad = generate_ones_grad(expect.shape, dtype)
        torch_grad = torch.tensor(grad, dtype=torch_dtype_map[dtype])
        expect_grad = generate_expect_backward_output(
            torch_x, dim, torch_index, torch_grad
        )
        if mode == 'pynative':
            output_grad = index_select_backward_func(
                ms.Tensor(x), dim, ms.Tensor(index, ms.int32)
            )
        else:
            output_grad = jit(index_select_backward_func, backend="ms_backend",
                              jit_level="O0")(
                ms.Tensor(x), dim, ms.Tensor(index, ms.int32)
            )
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dim', [0, 1, 2, -1])
def test_index_select_different_dims(mode, dim):
    """
    Feature: dim parameter coverage for index_select operator.
    Description: test index_select with different dimensions.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x = generate_random_input((2, 3, 4), np.float32)
    index = [0, 1]
    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_index = torch.tensor(index, dtype=torch.int32)
    expect = generate_expect_forward_output(
        torch_x, dim, torch_index)

    if mode == 'pynative':
        output = index_select_forward_func(ms.Tensor(x), dim,
                                           ms.Tensor(index, ms.int32))
    else:
        output = jit(index_select_forward_func, backend="ms_backend",
                     jit_level="O0")(
            ms.Tensor(x), dim, ms.Tensor(index, ms.int32))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Backward test
    grad = generate_ones_grad(expect.shape, np.float32)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, dim, torch_index, torch_grad
    )
    if mode == 'pynative':
        output_grad = index_select_backward_func(
            ms.Tensor(x), dim, ms.Tensor(index, ms.int32)
        )
    else:
        output_grad = jit(index_select_backward_func, backend="ms_backend",
                          jit_level="O0")(
            ms.Tensor(x), dim, ms.Tensor(index, ms.int32)
        )
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('index_list', [
    [0],
    [0, 2],
    [1, 0, 2],
    [0, 1, 2, 0],
])
def test_index_select_index_variations(mode, index_list):
    """
    Feature: index variations for index_select operator.
    Description: test index_select with different index lists.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x = generate_random_input((2, 3, 4), np.float32)
    dim = 1
    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_index = torch.tensor(index_list, dtype=torch.int32)
    expect = generate_expect_forward_output(
        torch_x, dim, torch_index)

    if mode == 'pynative':
        output = index_select_forward_func(ms.Tensor(x), dim,
                                           ms.Tensor(index_list,
                                                     ms.int32))
    else:
        output = jit(index_select_forward_func, backend="ms_backend",
                     jit_level="O0")(
            ms.Tensor(x), dim, ms.Tensor(index_list, ms.int32))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Backward test
    grad = generate_ones_grad(expect.shape, np.float32)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, dim, torch_index, torch_grad
    )
    if mode == 'pynative':
        output_grad = index_select_backward_func(
            ms.Tensor(x), dim, ms.Tensor(index_list, ms.int32)
        )
    else:
        output_grad = jit(index_select_backward_func, backend="ms_backend",
                          jit_level="O0")(
            ms.Tensor(x), dim, ms.Tensor(index_list, ms.int32)
        )
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_select_non_contiguous(mode):
    """
    Feature: non-contiguous input support for index_select operator.
    Description: test index_select with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    pt_x_base = torch.tensor(x, requires_grad=True, dtype=torch.float32)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    dim = 0
    index = [0, 1]
    torch_index = torch.tensor(index, dtype=torch.int32)
    # Forward test
    expect = generate_expect_forward_output(
        pt_x, dim, torch_index)
    if mode == 'pynative':
        output = index_select_forward_func(ms_x, dim,
                                           ms.Tensor(index, ms.int32))
    else:
        output = jit(index_select_forward_func, backend="ms_backend",
                     jit_level="O0")(ms_x, dim,
                                     ms.Tensor(index, ms.int32))
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Backward test
    grad = generate_ones_grad(expect.shape, dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(pt_x, dim, torch_index,
                                                  torch_grad)
    if mode == 'pynative':
        output_grad = index_select_backward_func(ms_x, dim,
                                                 ms.Tensor(index, ms.int32))
    else:
        output_grad = jit(index_select_backward_func, backend="ms_backend",
                          jit_level="O0")(ms_x, dim,
                                          ms.Tensor(index, ms.int32))
    allclose_nparray(expect_grad.numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_select_empty_tensor(mode):
    """
    Feature: empty tensor support for index_select operator.
    Description: test index_select with empty tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Test cases with empty tensors
    test_cases = [
        ((0, 3), 0, []),  # Empty input, empty index
        ((2, 0, 4), 1, []),  # Empty dimension, empty index
        ((3, 4), 0, []),  # Non-empty input, empty index
    ]

    for shape, dim, index_list in test_cases:
        x = generate_random_input(shape, np.float32)
        torch_x = torch.tensor(x, requires_grad=True,
                               dtype=torch.float32)
        torch_index = torch.tensor(index_list, dtype=torch.int32)

        # Forward test
        expect = generate_expect_forward_output(torch_x, dim, torch_index)

        if mode == 'pynative':
            output = index_select_forward_func(ms.Tensor(x), dim,
                                               ms.Tensor(index_list,
                                                         ms.int32))
        else:
            output = jit(index_select_forward_func, backend="ms_backend",
                         jit_level="O0")(
                ms.Tensor(x), dim, ms.Tensor(index_list, ms.int32))

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)

        # Backward test
        grad = generate_ones_grad(expect.shape, np.float32)
        torch_grad = torch.tensor(grad, dtype=torch.float32)
        expect_grad = generate_expect_backward_output(torch_x, dim,
                                                      torch_index, torch_grad)
        output_grad = index_select_backward_func(
            ms.Tensor(x), dim, ms.Tensor(index_list, ms.int32))
        allclose_nparray(expect_grad.numpy(), output_grad.asnumpy(),
                         equal_nan=True)
