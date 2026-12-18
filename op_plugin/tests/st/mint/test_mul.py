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
""" mul op test case """
# pylint: disable=unused-variable
# pylint: disable=W0622
import random
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch


# Set fixed random seed for reproducibility
np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_scalar_input():
    """Generate test data."""
    return random.random()


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(input, other):
    """Generate test data."""
    return torch.mul(input, other)


def generate_expect_backward_output(input, other, grad):
    """Generate test data."""
    input.requires_grad = True
    out = torch.mul(input, other)
    out.backward(grad)
    dx = input.grad
    return dx


def mul_forward_func(input, other):
    """MindSpore forward function wrapper."""
    return mint.mul(input, other)


def mul_backward_func(input, other):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(mul_forward_func, (0,))(input, other)


KBK_MUL_FORWARD = jit(mul_forward_func, backend="ms_backend", jit_level="O0")
KBK_MUL_BACKWARD = jit(mul_backward_func, backend="ms_backend", jit_level="O0")


def mul_forward(mode, input, other):
    """Mul forward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return mul_forward_func(input, other)
    return KBK_MUL_FORWARD(input, other)


def mul_backward(mode, input, other):
    """Mul backward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return mul_backward_func(input, other)
    return KBK_MUL_BACKWARD(input, other)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mul_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function mul.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x),
                                            torch.Tensor(other))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(other), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = mul_forward(mode, ms.Tensor(x), ms.Tensor(other))
        output_grad = mul_backward(mode, ms.Tensor(x), ms.Tensor(other))
    else:
        output = mul_forward(mode, ms.Tensor(x), ms.Tensor(other))
        output_grad = mul_backward(mode, ms.Tensor(x), ms.Tensor(other))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_muls_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function mul.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_scalar_input()
    expect = generate_expect_forward_output(torch.Tensor(x), other)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), other, torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = mul_forward(mode, ms.Tensor(x), other)
        output_grad = mul_backward(mode, ms.Tensor(x), other)
    else:
        output = mul_forward(mode, ms.Tensor(x), other)
        output_grad = mul_backward(mode, ms.Tensor(x), other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_mul_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for mul operator.
    Description: test mul with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x = generate_random_input((3, 3), dtype)
    other = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64
    }
    torch_x = torch.tensor(x,
                           dtype=torch_dtype_map.get(dtype, torch.float32))
    torch_other = torch.tensor(
        other, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x, torch_other)
    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)
    output = mul_forward(mode, ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape_pair', [
    ((2, 3), (2, 3)),  # Same shape
    ((2, 3), (3,)),  # Broadcast last dim
    ((2, 1, 3), (3,)),  # Broadcast multiple dims
    ((1,), (2, 3)),  # Broadcast scalar-like
    ((2, 3, 4), (4,)),  # 3D with 1D
])
def test_mul_broadcast(mode, shape_pair):
    """
    Feature: broadcasting for mul operator.
    Description: test mul with different shape combinations.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    shape_a, shape_b = shape_pair
    x = generate_random_input(shape_a, np.float32)
    other = generate_random_input(shape_b, np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x),
                                            torch.Tensor(other))
    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)
    output = mul_forward(mode, ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mul_empty_tensor(mode):
    """
    Feature: empty tensor handling for mul operator.
    Description: test mul with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        other = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.Tensor(x),
                                                torch.Tensor(other))
        ms_x = ms.Tensor(x)
        ms_other = ms.Tensor(other)
        output = mul_forward(mode, ms_x, ms_other)
        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16])
def test_mul_vmap(mode, batch_size):
    """
    Feature: vmap support for mul operator.
    Description: test mul with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x = generate_random_input((batch_size, 2, 3), np.float32)
    other = generate_random_input((batch_size, 2, 3), np.float32)
    torch_x = torch.tensor(x)
    torch_other = torch.tensor(other)
    expect = generate_expect_forward_output(torch_x, torch_other)
    vmap_mul = vmap(mul_forward_func, in_axes=(0, 0))
    if mode == 'KBK':
        vmap_mul = jit(vmap_mul, backend="ms_backend", jit_level="O0")
    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)
    output = vmap_mul(ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mul_non_contiguous(mode):
    """
    Feature: non-contiguous input support for mul operator.
    Description: test mul with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    other = generate_random_input((2, 3, 4), dtype)

    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    pt_other_base = torch.tensor(other)
    pt_other = pt_other_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    assert not pt_other.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    ms_other_base = ms.Tensor(other)
    ms_other = mint.transpose(ms_other_base, 0, 1)
    assert not ms_x.is_contiguous()
    assert not ms_other.is_contiguous()

    expect = generate_expect_forward_output(pt_x, pt_other)
    output = mul_forward(mode, ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
