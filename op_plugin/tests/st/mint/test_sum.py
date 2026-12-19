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
""" sum op test case """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch


def generate_random_input(shape, dtype):
    """Generate random input data for sum operator tests."""
    if np.issubdtype(dtype, np.complexfloating):
        float_dtype = np.float32 if dtype == np.complex64 else np.float64
        real_part = np.random.uniform(-1, 1, shape).astype(float_dtype)
        imag_part = np.random.uniform(-1, 1, shape).astype(float_dtype)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-10, 11, shape).astype(dtype)
    if dtype == np.bool_:
        return np.random.choice([True, False], shape)
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values for operator testing."""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        if x.size > 0:
            x.reshape(-1)[0] = np.inf
            x.reshape(-1)[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        if x.size > 0:
            x.reshape(-1)[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "one":
        return np.ones(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_expect_forward_output(x, dim=None, keepdim=False, dtype=None):
    """Generate test data."""
    return torch.sum(x, dim=dim, keepdim=keepdim, dtype=dtype)


def generate_expect_backward_output(x, grad, dim=None, keepdim=False):
    """Generate test data."""
    x_leaf = x.clone().detach().requires_grad_(True)
    out = torch.sum(x_leaf, dim=dim, keepdim=keepdim)
    out.backward(grad)
    dx = x_leaf.grad
    return dx


def sum_forward_func(x, dim=None, keepdim=False, dtype=None):
    """MindSpore forward function wrapper."""
    return mint.sum(x, dim=dim, keepdim=keepdim, dtype=dtype)


def sum_backward_func(x, dim=None, keepdim=False):
    """MindSpore backward (grad) function wrapper."""
    def forward(x):
        """Helper function."""
        return sum_forward_func(x, dim=dim, keepdim=keepdim)
    return ops.grad(forward, (0,))(x)


def _set_ms_mode(mode):
    """Helper function."""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def _check_sum_forward_backward(torch_x, ms_x, dim, keepdim):
    """Check sum forward output and backward gradients against PyTorch reference."""
    expect = generate_expect_forward_output(torch_x, dim, keepdim)
    out = sum_forward_func(ms_x, dim, keepdim)
    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)

    grad_np = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    grad = torch.tensor(grad_np)
    expect_grad = generate_expect_backward_output(torch_x, grad, dim, keepdim)
    out_grad = sum_backward_func(ms_x, dim, keepdim)
    expect_grad_np = expect_grad.detach().numpy()
    out_grad_np = out_grad.asnumpy()
    allclose_nparray(expect_grad_np, out_grad_np, equal_nan=True)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sum_ext_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function sum_ext.
    Expectation: expect correct result.
    """
    _set_ms_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    dim = (0, 1)
    torch_x = torch.tensor(x, dtype=torch.float32)
    ms_x = ms.Tensor(x)
    _check_sum_forward_backward(torch_x, ms_x, dim, False)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize(
    'shape',
    [(), (1,), (2, 3), (2, 3, 4), (2, 2, 3, 4), (2, 1, 2, 3, 4)]
)
def test_sum_ext_dim_keepdim_coverage(mode, shape):
    """
    Feature: dimension and keepdim coverage for sum_ext.
    Description: test mint.sum with dim=None/single dim/negative dim.
    Variations: keepdim True/False.
    Expectation: results match PyTorch implementation.
    """
    _set_ms_mode(mode)
    x_np = generate_random_input(shape, np.float32)
    dims = [None]
    if len(shape) > 0:
        dims.extend(list(range(len(shape))))
        dims.extend(list(range(-1, -len(shape) - 1, -1)))
    for dim in dims:
        keepdims = [False] if dim is None else [True, False]
        for keepdim in keepdims:
            torch_x = torch.tensor(x_np, dtype=torch.float32)
            ms_x = ms.Tensor(x_np)
            _check_sum_forward_backward(torch_x, ms_x, dim, keepdim)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sum_ext_tuple_dim(mode):
    """
    Feature: tuple dim coverage for sum_ext.
    Description: test mint.sum with tuple dims including unsorted dims.
    Expectation: results match PyTorch implementation.
    """
    _set_ms_mode(mode)
    x_np = generate_random_input((2, 3, 4, 5), np.float32)
    tuple_dims = [(0, 1), (1, 3), (3, 1), (-1, -3)]
    for dim in tuple_dims:
        for keepdim in [True, False]:
            torch_x = torch.tensor(x_np, dtype=torch.float32)
            ms_x = ms.Tensor(x_np)
            _check_sum_forward_backward(torch_x, ms_x, dim, keepdim)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize(
    'special_type',
    ['inf', 'nan', 'zero', 'one', 'large', 'small']
)
def test_sum_ext_special_values(mode, special_type):
    """
    Feature: special values coverage for sum_ext.
    Description: test mint.sum with inf/nan/zero/one/large/small values.
    Expectation: results match PyTorch implementation.
    """
    _set_ms_mode(mode)
    x_np = generate_special_input((2, 3, 4), np.float32, special_type)
    dims = [None, 0, 1, -1]
    for dim in dims:
        keepdims = [False] if dim is None else [True, False]
        for keepdim in keepdims:
            torch_x = torch.tensor(x_np, dtype=torch.float32)
            ms_x = ms.Tensor(x_np)
            _check_sum_forward_backward(torch_x, ms_x, dim, keepdim)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sum_ext_empty_tensor(mode):
    """
    Feature: empty tensor handling for sum_ext.
    Description: test mint.sum with empty tensors over different dims.
    Variations: keepdim True/False.
    Expectation: results match PyTorch implementation.
    """
    _set_ms_mode(mode)
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x_np = generate_random_input(shape, np.float32)
        dims = [None]
        if len(shape) > 0:
            dims.extend(list(range(len(shape))))
            dims.extend(list(range(-1, -len(shape) - 1, -1)))
        for dim in dims:
            keepdims = [False] if dim is None else [True, False]
            for keepdim in keepdims:
                torch_x = torch.tensor(x_np, dtype=torch.float32)
                ms_x = ms.Tensor(x_np)
                _check_sum_forward_backward(torch_x, ms_x, dim, keepdim)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sum_ext_non_contiguous(mode):
    """
    Feature: non-contiguous input support for sum_ext.
    Description: test mint.sum on non-contiguous tensors.
    Expectation: results match PyTorch implementation.
    """
    _set_ms_mode(mode)
    x_np = generate_random_input((2, 3, 4), np.float32)
    pt_x = torch.tensor(x_np).transpose(0, 1)
    ms_x = mint.transpose(ms.Tensor(x_np), 0, 1)
    dims = [None, 0, 1, 2, -1]
    for dim in dims:
        keepdims = [False] if dim is None else [True, False]
        for keepdim in keepdims:
            _check_sum_forward_backward(pt_x, ms_x, dim, keepdim)
