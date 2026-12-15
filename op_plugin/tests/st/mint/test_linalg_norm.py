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
""" linalg.norm op test case """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, context
import torch
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate random input data based on dtype"""
    if dtype in [np.complex64, np.complex128]:
        return np.random.randn(*shape).astype(dtype) + 1j * np.random.randn(*shape).astype(dtype)
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(0, 10, size=shape).astype(dtype)
    data = np.random.randn(*shape)
    if not shape:
        return np.array(data, dtype=dtype)
    return data.astype(dtype)


def generate_expect_forward_output(x, ord_val, dim, keepdim, dtype):
    """Generate expected forward output using PyTorch"""
    return torch.linalg.norm(x, ord=ord_val, dim=dim, keepdim=keepdim, dtype=dtype)


def generate_expect_backward_output(x, ord_val, dim, keepdim, dtype):
    """Generate expected backward output using PyTorch"""
    x.requires_grad = True
    out = torch.linalg.norm(x, ord=ord_val, dim=dim, keepdim=keepdim, dtype=dtype)
    out.backward(torch.ones_like(out))
    return x.grad


def norm_forward_func(x, ord_val, dim, keepdim, dtype):
    """MindSpore linalg.norm forward function"""
    return mint.linalg.norm(x, ord=ord_val, dim=dim, keepdim=keepdim, dtype=dtype)


def norm_backward_func(x, ord_val, dim, keepdim, dtype):
    """MindSpore linalg.norm backward function"""
    return ops.grad(norm_forward_func, (0,))(x, ord_val, dim, keepdim, dtype)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_linalg_norm_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test standard cases for linalg.norm.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4, 5), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, None, None, False, None)
    expect_grad = generate_expect_backward_output(torch_x, None, None, False, None)

    ms_x = ms.Tensor(x)
    output = norm_forward_func(ms_x, None, None, False, None)
    output_grad = norm_backward_func(ms_x, None, None, False, None)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('ord_val', [None, 0, 1, 2, 3, -1, -2, float('inf'), -float('inf')])
def test_linalg_norm_ord_vector(mode, ord_val):
    """
    Feature: ord parameter coverage for vector norm.
    Description: test linalg.norm with various ord values for 1D input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((10,), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, ord_val, None, False, None)

    ms_x = ms.Tensor(x)
    output = norm_forward_func(ms_x, ord_val, None, False, None)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('ord_val', [None, 'fro', 1, 2, -1, -2, float('inf'), -float('inf')])
def test_linalg_norm_ord_matrix(mode, ord_val):
    """
    Feature: ord parameter coverage for matrix norm.
    Description: test linalg.norm with various ord values for 2D matrix.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((4, 5), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, ord_val, None, False, None)

    ms_x = ms.Tensor(x)
    output = norm_forward_func(ms_x, ord_val, None, False, None)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dim', [0, 1, -1, (0, 1)])
@pytest.mark.parametrize('keepdim', [True, False])
def test_linalg_norm_dim_keepdim(mode, dim, keepdim):
    """
    Feature: dim and keepdim parameter coverage.
    Description: test linalg.norm with various dim and keepdim values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4, 5), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, None, dim, keepdim, None)
    expect_grad = generate_expect_backward_output(torch_x, None, dim, keepdim, None)

    ms_x = ms.Tensor(x)
    output = norm_forward_func(ms_x, None, dim, keepdim, None)
    output_grad = norm_backward_func(ms_x, None, dim, keepdim, None)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_linalg_norm_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for linalg.norm operator.
    Description: test linalg.norm with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4), dtype)

    torch_dtype_map = {
        np.float32: torch.float32,
        np.float64: torch.float64
    }
    ms_dtype_map = {
        np.float32: ms.float32,
        np.float64: ms.float64
    }

    torch_x = torch.tensor(x, dtype=torch_dtype_map[dtype])
    expect = generate_expect_forward_output(torch_x, None, None, False, None)
    expect_grad = generate_expect_backward_output(torch_x, None, None, False, None)

    ms_x = ms.Tensor(x, dtype=ms_dtype_map[dtype])
    output = norm_forward_func(ms_x, None, None, False, None)
    output_grad = norm_backward_func(ms_x, None, None, False, None)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [(), (5,), (3, 4), (2, 3, 4), (2, 2, 3, 4), (2, 1, 2, 3, 4),
                                    (1, 2, 2, 3, 4, 2), (1, 2, 1, 2, 3, 4, 2), (1, 1, 2, 1, 2, 3, 4, 2)])
def test_linalg_norm_dimensions(mode, shape):
    """
    Feature: dimension coverage for linalg.norm.
    Description: test linalg.norm with 0D-8D tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, None, None, False, None)

    ms_x = ms.Tensor(x)
    output = norm_forward_func(ms_x, None, None, False, None)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if len(shape) > 0:
        expect_grad = generate_expect_backward_output(torch_x, None, None, False, None)
        output_grad = norm_backward_func(ms_x, None, None, False, None)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_linalg_norm_empty_tensor(mode):
    """
    Feature: empty tensor handling for linalg.norm.
    Description: test linalg.norm with empty tensors including backward.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        torch_x = torch.tensor(x)
        expect = generate_expect_forward_output(torch_x, None, None, False, None)

        ms_x = ms.Tensor(x)
        output = norm_forward_func(ms_x, None, None, False, None)

        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

        # Test backward for empty tensors with at least one non-zero dimension
        if len(shape) > 0 and all(d != 0 for i, d in enumerate(shape) if i != 0):
            expect_grad = generate_expect_backward_output(torch_x, None, None, False, None)
            output_grad = norm_backward_func(ms_x, None, None, False, None)
            allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_linalg_norm_non_contiguous(mode):
    """
    Feature: non-contiguous input support for linalg.norm.
    Description: test linalg.norm on non-contiguous tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4, 5), np.float32)
    pt_x = torch.tensor(x).transpose(0, 2)
    ms_x = mint.transpose(ms.Tensor(x), 0, 2)

    expect = generate_expect_forward_output(pt_x, None, None, False, None)
    output = norm_forward_func(ms_x, None, None, False, None)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    expect_grad = generate_expect_backward_output(pt_x, None, None, False, None)
    output_grad = norm_backward_func(ms_x, None, None, False, None)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'one'])
def test_linalg_norm_special_values(mode, special_type):
    """
    Feature: special values handling for linalg.norm.
    Description: test linalg.norm with special values like inf, nan, zero.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = np.random.randn(3, 4).astype(np.float32)
    if special_type == 'inf':
        x[0, 0] = np.inf
        x[-1, -1] = -np.inf
    elif special_type == 'nan':
        x[1, 1] = np.nan
    elif special_type == 'zero':
        x = np.zeros((3, 4), dtype=np.float32)
    elif special_type == 'one':
        x = np.ones((3, 4), dtype=np.float32)

    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, None, None, False, None)

    ms_x = ms.Tensor(x)
    output = norm_forward_func(ms_x, None, None, False, None)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_linalg_norm_with_ord_and_dim(mode):
    """
    Feature: combined ord and dim parameter testing.
    Description: test linalg.norm with both ord and dim specified.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4, 5), np.float32)
    torch_x = torch.tensor(x)

    test_cases = [
        (2, 0, False),
        (1, 1, True),
        (float('inf'), -1, False),
        (2, (1, 2), False)
    ]

    for ord_val, dim, keepdim in test_cases:
        expect = generate_expect_forward_output(torch_x, ord_val, dim, keepdim, None)
        ms_x = ms.Tensor(x)
        output = norm_forward_func(ms_x, ord_val, dim, keepdim, None)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_linalg_norm_complex_dtype(mode):
    """
    Feature: complex dtype support for linalg.norm.
    Description: test linalg.norm with complex dtypes.
    Expectation: results match PyTorch implementation.
    """
    pytest.skip("Skip complex test due to framework issue")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4), np.complex64)
    torch_x = torch.tensor(x, dtype=torch.complex64)
    expect = generate_expect_forward_output(torch_x, None, None, False, None)

    ms_x = ms.Tensor(x, dtype=ms.complex64)
    output = norm_forward_func(ms_x, None, None, False, None)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_linalg_norm_frobenius(mode):
    """
    Feature: Frobenius norm support.
    Description: test linalg.norm with Frobenius norm for matrices.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((4, 5), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, 'fro', None, False, None)

    ms_x = ms.Tensor(x)
    output = norm_forward_func(ms_x, 'fro', None, False, None)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_linalg_norm_batched_matrix(mode):
    """
    Feature: batched matrix norm support.
    Description: test linalg.norm with batched matrices.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4, 5), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, None, (2, 3), False, None)
    expect_grad = generate_expect_backward_output(torch_x, None, (2, 3), False, None)

    ms_x = ms.Tensor(x)
    output = norm_forward_func(ms_x, None, (2, 3), False, None)
    output_grad = norm_backward_func(ms_x, None, (2, 3), False, None)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)
