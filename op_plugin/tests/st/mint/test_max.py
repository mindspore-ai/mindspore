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


def generate_expect_forward_output(x):
    """Generate test data."""
    return torch.max(x)


def generate_expect_backward_output(x, grad):
    """Generate expected backward output for max using PyTorch autograd."""
    if x.is_leaf:
        x.requires_grad_(True)
        out = torch.max(x)
        out.backward(grad)
        return x.grad

    x_leaf = x.detach().clone().requires_grad_(True)
    out = torch.max(x_leaf)
    out.backward(grad)
    return x_leaf.grad


def max_forward_func(x):
    """MindSpore forward function wrapper."""
    return mint.max(x)


def max_backward_func(x):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(max_forward_func, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_max_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function max.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = max_forward_func(ms.Tensor(x))
    else:
        output = (jit(max_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_max_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for max operator.
    Description: test max with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input((2, 3, 4), dtype)
    torch_dtype_map = {np.float16: torch.float16,
                       np.float32: torch.float32,
                       np.float64: torch.float64}
    torch_x = torch.tensor(x,
                           dtype=torch_dtype_map.get(dtype,
                                                     torch.float32))
    expect = generate_expect_forward_output(torch_x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = max_forward_func(ms.Tensor(x))
    else:
        output = (jit(max_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (1,),  # 1D
    (2, 3),  # 2D
    (2, 3, 4),  # 3D
    (2, 2, 3, 4),  # 4D
    (2, 2, 2, 3, 4),  # 5D
])
def test_max_dimensions(mode, shape):
    """
    Feature: dimension coverage for max operator.
    Description: test max with 1D to 5D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x)

    if mode == 'pynative':
        output = max_forward_func(ms.Tensor(x))
    else:
        output = (jit(max_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_max_non_contiguous(mode):
    """
    Feature: non-contiguous input support for max operator.
    Description: test max with non-contiguous tensor input.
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

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    # Forward test
    expect = generate_expect_forward_output(pt_x)
    output = max_forward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Backward test
    grad = generate_ones_grad((), dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(pt_x, torch_grad)
    output_grad = max_backward_func(ms_x)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)
