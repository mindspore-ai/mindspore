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
""" cumsum op test case """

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
    return np.random.randn(*shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, dim, dtype=None):
    """Generate test data."""
    return torch.cumsum(x, dim, dtype=dtype)


def generate_expect_backward_output(x, grad, dim, dtype=None):
    """Generate expected backward output for cumsum using PyTorch autograd."""
    if x.is_leaf:
        x.requires_grad_(True)
    else:
        if not x.requires_grad:
            x = x.detach().clone()
            x.requires_grad_(True)
        x.retain_grad()
    out = torch.cumsum(x, dim, dtype=dtype)
    out.backward(grad)
    return x.grad


def cumsum_forward_func(x, dim, dtype=None):
    """MindSpore forward function wrapper."""
    return mint.cumsum(x, dim, dtype=dtype)


def cumsum_backward_func(x, dim, dtype=None):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(cumsum_forward_func, (0,))(x, dim, dtype=dtype)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cumsum_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function cumsum.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    dim = np.random.randint(0, 3, dtype=np.int64)

    expect = generate_expect_forward_output(torch.Tensor(x), dim)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad), dim)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cumsum_forward_func(ms.Tensor(x), dim.item())
        output_grad = cumsum_backward_func(ms.Tensor(x), dim.item())
    else:
        output = (jit(cumsum_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), dim.item())
        output_grad = (jit(cumsum_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), dim.item())

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_cumsum_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for cumsum operator.
    Description: test cumsum with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input((2, 3, 4), dtype)
    dim = 1
    torch_dtype_map = {np.float32: torch.float32,
                       np.float64: torch.float64}
    torch_x = torch.tensor(x,
                           dtype=torch_dtype_map.get(dtype,
                                                     torch.float32))
    expect = generate_expect_forward_output(torch_x, dim)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cumsum_forward_func(ms.Tensor(x), dim)
    else:
        output = (jit(cumsum_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), dim)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dim', [0, 1, 2, -1])
def test_cumsum_different_dims(mode, dim):
    """
    Feature: dim parameter coverage for cumsum operator.
    Description: test cumsum with different dimensions.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, dim)

    if mode == 'pynative':
        output = cumsum_forward_func(ms.Tensor(x), dim)
    else:
        output = (jit(cumsum_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), dim)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (5,),
    (2, 3),
    (2, 3, 4),
    (2, 2, 3, 4),
])
def test_cumsum_dimensions(mode, shape):
    """
    Feature: dimension coverage for cumsum operator.
    Description: test cumsum with different input dimensions.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x = generate_random_input(shape, np.float32)
    dim = 0
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, dim)

    if mode == 'pynative':
        output = cumsum_forward_func(ms.Tensor(x), dim)
    else:
        output = (jit(cumsum_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), dim)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cumsum_non_contiguous(mode):
    """
    Feature: non-contiguous input support for cumsum operator.
    Description: test cumsum with non-contiguous tensor input.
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
    # Forward test
    expect = generate_expect_forward_output(pt_x, dim)
    if mode == 'pynative':
        output = cumsum_forward_func(ms_x, dim)
    else:
        output = (jit(cumsum_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Backward test
    grad = generate_ones_grad(expect.shape, dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(pt_x, torch_grad, dim)
    if mode == 'pynative':
        output_grad = cumsum_backward_func(ms_x, dim)
    else:
        output_grad = (jit(cumsum_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x, dim)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cumsum_empty_tensor(mode):
    """
    Feature: empty tensor support for cumsum operator.
    Description: test cumsum with empty tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Test empty tensors
    test_cases = [
        ((0,), 0),  # 1D empty
        ((0, 3), 0),  # Empty on dim 0
        ((2, 0), 1),  # Empty on dim 1
        ((0, 3, 4), 0),  # 3D empty on dim 0
    ]

    for shape, dim in test_cases:
        x = generate_random_input(shape, np.float32)
        torch_x = torch.tensor(x, requires_grad=True,
                               dtype=torch.float32)
        # Forward test
        expect = generate_expect_forward_output(torch_x, dim)

        if mode == 'pynative':
            output = cumsum_forward_func(ms.Tensor(x), dim)
        else:
            output = (jit(cumsum_forward_func, backend="ms_backend",
                          jit_level="O0"))(ms.Tensor(x), dim)

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)

        # Backward test
        grad = generate_ones_grad(expect.shape, np.float32)
        torch_grad = torch.tensor(grad, dtype=torch.float32)
        expect_grad = generate_expect_backward_output(torch_x, torch_grad,
                                                      dim)
        if mode == 'pynative':
            output_grad = cumsum_backward_func(ms.Tensor(x), dim)
        else:
            output_grad = (jit(cumsum_backward_func, backend="ms_backend",
                               jit_level="O0"))(ms.Tensor(x), dim)
        allclose_nparray(expect_grad.detach().numpy(),
                         output_grad.asnumpy(), equal_nan=True)
