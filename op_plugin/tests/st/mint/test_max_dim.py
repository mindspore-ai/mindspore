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
""" max op test case """
# pylint: disable=unused-variable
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
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, dim, keepdim):
    """Generate test data."""
    return torch.max(x, dim, keepdim)


def generate_expect_backward_output(x, dim, keepdim, grad):
    """Generate expected backward output for max along dim using PyTorch autograd."""
    if x.is_leaf:
        x.requires_grad_(True)
    else:
        if not x.requires_grad:
            x = x.detach().clone()
            x.requires_grad_(True)
        x.retain_grad()
    out = torch.max(x, dim, keepdim)
    out.values.backward(grad)
    return x.grad


def max_forward_func(x, dim, keepdim):
    """MindSpore forward function wrapper."""
    return mint.max(x, dim, keepdim)


def max_backward_func(x, dim, keepdim):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(max_forward_func, (0,))(x, dim, keepdim)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_max_dim_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function max_dim.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    dim = 1
    keepdim = False
    expect = generate_expect_forward_output(torch.Tensor(x), dim, keepdim)

    grad = generate_ones_grad(expect.values.shape,
                              expect.values.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), dim, keepdim, torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = max_forward_func(ms.Tensor(x), dim, keepdim)
        output_grad = max_backward_func(ms.Tensor(x), dim, keepdim)
    else:
        output = (jit(max_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), dim, keepdim)
        output_grad = (jit(max_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), dim, keepdim)

    allclose_nparray(expect.values.detach().numpy(), output[0].asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_max_dim_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for max_dim operator.
    Description: test max_dim with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input((2, 3, 4), dtype)
    dim = 1
    keepdim = False
    torch_dtype_map = {np.float16: torch.float16,
                       np.float32: torch.float32,
                       np.float64: torch.float64}
    torch_x = torch.tensor(x,
                           dtype=torch_dtype_map.get(dtype,
                                                     torch.float32))
    expect = generate_expect_forward_output(torch_x, dim, keepdim)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = max_forward_func(ms.Tensor(x), dim, keepdim)
    else:
        output = (jit(max_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), dim, keepdim)

    allclose_nparray(expect.values.detach().numpy(), output[0].asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('keepdim', [True, False])
def test_max_dim_keepdim(mode, keepdim):
    """
    Feature: keepdim parameter for max_dim operator.
    Description: test max_dim with keepdim True and False.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x = generate_random_input((2, 3, 4), np.float32)
    dim = 1
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, dim, keepdim)

    if mode == 'pynative':
        output = max_forward_func(ms.Tensor(x), dim, keepdim)
    else:
        output = (jit(max_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), dim, keepdim)

    allclose_nparray(expect.values.detach().numpy(), output[0].asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dim', [0, 1, 2, -1])
def test_max_dim_different_dims(mode, dim):
    """
    Feature: dim parameter coverage for max_dim operator.
    Description: test max_dim with different dimension values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x = generate_random_input((2, 3, 4), np.float32)
    keepdim = False
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, dim, keepdim)

    if mode == 'pynative':
        output = max_forward_func(ms.Tensor(x), dim, keepdim)
    else:
        output = (jit(max_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), dim, keepdim)

    allclose_nparray(expect.values.detach().numpy(), output[0].asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_max_dim_non_contiguous(mode):
    """
    Feature: non-contiguous input support for max_dim operator.
    Description: test max_dim with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    pt_x_base = torch.tensor(x, requires_grad=True,
                             dtype=torch.float32)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    dim = 0
    keepdim = False
    # Forward test
    expect = generate_expect_forward_output(pt_x, dim, keepdim)
    output = max_forward_func(ms_x, dim, keepdim)
    allclose_nparray(expect.values.detach().numpy(), output[0].asnumpy(),
                     equal_nan=True)

    # Backward test
    grad = generate_ones_grad(expect.values.shape, dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(pt_x, dim, keepdim,
                                                  torch_grad)
    output_grad = max_backward_func(ms_x, dim, keepdim)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)
