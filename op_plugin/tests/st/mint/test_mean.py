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
""" mean op test case """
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
    if dtype == np.bool_:
        return np.random.choice([True, False], size=shape)
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(0, 10, size=shape).astype(dtype)

    data = np.random.randn(*shape)
    if not shape:
        return np.array(data, dtype=dtype)
    return data.astype(dtype)


def generate_expect_forward_output(x, dim, keepdim, dtype):
    """Generate expected forward output using PyTorch"""
    target_dtype = dtype
    if target_dtype is None and not x.is_floating_point() and not x.is_complex():
        target_dtype = torch.float32
    return torch.mean(x, dim=dim, keepdim=keepdim, dtype=target_dtype)


def generate_expect_backward_output(x, dim, keepdim, dtype):
    """Generate expected backward output using PyTorch"""
    x.requires_grad = True
    target_dtype = dtype
    if target_dtype is None and not x.is_floating_point() and not x.is_complex():
        target_dtype = torch.float32

    out = torch.mean(x, dim=dim, keepdim=keepdim, dtype=target_dtype)
    out.backward(torch.ones_like(out))
    return x.grad


def mean_forward_func(x, dim, keepdim, dtype):
    """MindSpore mean forward function"""
    return mint.mean(x, dim=dim, keepdim=keepdim, dtype=dtype)


def mean_backward_func(x, dim, keepdim, dtype):
    """MindSpore mean backward function"""
    return ops.grad(mean_forward_func, (0,))(x, dim, keepdim, dtype)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mean_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test standard cases for mean.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4, 5), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, None, False, None)
    expect_grad = generate_expect_backward_output(torch_x, None, False, None)

    ms_x = ms.Tensor(x)
    output = mean_forward_func(ms_x, None, False, None)
    output_grad = mean_backward_func(ms_x, None, False, None)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dim', [0, 1, (0, 2), [-1]])
@pytest.mark.parametrize('keepdim', [True, False])
def test_mean_params(mode, dim, keepdim):
    """
    Feature: standard forward, backward features.
    Description: test function mean with params.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4, 5), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, dim, keepdim, None)
    expect_grad = generate_expect_backward_output(torch_x, dim, keepdim, None)

    ms_x = ms.Tensor(x)
    output = mean_forward_func(ms_x, dim, keepdim, None)
    output_grad = mean_backward_func(ms_x, dim, keepdim, None)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.complex64, np.complex128
])
def test_mean_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for mean operator.
    Description: test mean with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4), dtype)

    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.complex64: torch.complex64,
        np.complex128: torch.complex128
    }
    ms_dtype_map = {
        np.float16: ms.float16,
        np.float32: ms.float32,
        np.float64: ms.float64,
        np.complex64: ms.complex64,
        np.complex128: ms.complex128
    }

    torch_x = torch.tensor(x, dtype=torch_dtype_map[dtype])
    expect = generate_expect_forward_output(torch_x, None, False, None)

    ms_x = ms.Tensor(x, dtype=ms_dtype_map[dtype])
    output = mean_forward_func(ms_x, None, False, None)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if np.issubdtype(dtype, np.floating):
        expect_grad = generate_expect_backward_output(torch_x, None, False, None)
        output_grad = mean_backward_func(ms_x, None, False, None)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mean_scalar(mode):
    """
    Feature: scalar support.
    Description: test function mean with scalar input.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, None, False, None)
    expect_grad = generate_expect_backward_output(torch_x, None, False, None)

    ms_x = ms.Tensor(x)
    output = mean_forward_func(ms_x, None, False, None)
    output_grad = mean_backward_func(ms_x, None, False, None)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mean_int_with_dtype(mode):
    """
    Feature: int input with dtype.
    Description: test function mean with int input and explicit output dtype.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((5, 5), np.int32)
    torch_x = torch.tensor(x)

    expect = generate_expect_forward_output(torch_x, None, False, torch.float32)

    ms_x = ms.Tensor(x)
    output = mean_forward_func(ms_x, None, False, ms.float32)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_mean_complex_backward(mode, dtype):
    """
    Feature: complex dtype backward support for mean operator.
    Description: test mean backward with complex dtypes.
    Expectation: results match PyTorch implementation.
    """
    pytest.skip("Skip complex_backward tests due to gradient not support for complex type currently.")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 3), dtype)

    torch_dtype = torch.complex64 if dtype == np.complex64 else torch.complex128
    torch_x = torch.tensor(x, requires_grad=True, dtype=torch_dtype)
    expect_grad = generate_expect_backward_output(torch_x, None, False, None)

    ms_dtype = ms.complex64 if dtype == np.complex64 else ms.complex128
    ms_x = ms.Tensor(x, dtype=ms_dtype)
    output_grad = mean_backward_func(ms_x, None, False, None)

    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)
