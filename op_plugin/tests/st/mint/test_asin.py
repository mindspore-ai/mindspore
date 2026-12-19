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
# pylint: disable=unused-variable
""" asin op test case """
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


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x):
    """Generate test data."""
    return torch.asin(x)


def generate_expect_backward_output(x, grad):
    """Generate test data."""
    x.requires_grad = True
    out = torch.asin(x)
    out.backward(grad)
    dx = x.grad
    return dx


def asin_forward_func(x):
    """MindSpore forward function wrapper."""
    return mint.asin(x)


def asin_backward_func(x):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(asin_forward_func, (0,))(x)


def get_asin_callables(mode):
    """Get MindSpore callables for different execution modes.

    In KBK mode, the callables must be invoked via jit wrapping.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        return asin_forward_func, asin_backward_func
    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    forward = jit(asin_forward_func, backend="ms_backend", jit_level="O0")
    backward = jit(asin_backward_func, backend="ms_backend", jit_level="O0")
    return forward, backward


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_asin_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function asin.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad))

    forward, backward = get_asin_callables(mode)
    output = forward(ms.Tensor(x))
    output_grad = backward(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_asin_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for asin operator.
    Description: test asin with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    forward, backward = get_asin_callables(mode)
    x = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64
    }
    torch_x = torch.tensor(x,
                           dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x)
    ms_x = ms.Tensor(x)
    output = forward(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    if dtype != np.float16:
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, torch.tensor(grad))
        output_grad = backward(ms_x)
        allclose_nparray(expect_grad.detach().numpy(),
                         output_grad.asnumpy(), equal_nan=True)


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
    (2, 1, 2, 1, 2, 2, 3, 4),  # 8D
])
def test_asin_dimensions(mode, shape):
    """
    Feature: dimension coverage for asin operator.
    Description: test asin with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    forward, _ = get_asin_callables(mode)
    dtype = np.float32
    x = generate_random_input(shape, dtype)
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x)
    ms_x = ms.Tensor(x, dtype=ms.float32)
    output = forward(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_asin_empty_tensor(mode):
    """
    Feature: empty tensor handling for asin operator.
    Description: test asin with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    forward, _ = get_asin_callables(mode)
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.Tensor(x))
        ms_x = ms.Tensor(x)
        output = forward(ms_x)
        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16])
def test_asin_vmap(mode, batch_size):
    """
    Feature: vmap support for asin operator.
    Description: test asin with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((batch_size, 2, 3), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    vmap_asin = vmap(asin_forward_func, in_axes=0)
    if mode != 'pynative':
        vmap_asin = jit(vmap_asin, backend="ms_backend", jit_level="O0")
    ms_x = ms.Tensor(x)
    output = vmap_asin(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_asin_non_contiguous(mode):
    """
    Feature: non-contiguous input support for asin operator.
    Description: test asin with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    forward, _ = get_asin_callables(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()
    expect = generate_expect_forward_output(pt_x)
    output = forward(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
