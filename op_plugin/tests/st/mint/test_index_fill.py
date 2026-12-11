#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd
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
""" index_fill op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch


# Set fixed random seed for reproducibility
np.random.seed(42)


def generate_random_input(shape, dtype, low=-1.0, high=1.0):
    """Generate random input data"""
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(low, high, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(low, high, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(low, high, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate special input data"""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x.flat[0] = np.inf
        if x.size > 1:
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
    """Generate test data."""
    return np.ones(shape).astype(dtype)


class IndexFillParams:
    """Parameter bundle for index_fill expect functions."""
    def __init__(self, dim, index, value):
        self.dim = dim
        self.index = index
        self.value = value


class IndexFillModule(torch.nn.Module):
    """Torch module used to generate reference outputs for index_fill."""
    def forward(self, x, params):
        """Helper function."""
        return torch.index_fill(x, params.dim, params.index, params.value)


def generate_expect_forward_output(x, params):
    """Generate test data using torch.index_fill (non-inplace)."""
    return torch.index_fill(x, params.dim, params.index, params.value)


def generate_expect_backward_output(x, params, grad):
    """Generate test data."""
    x = x.clone().detach().requires_grad_(True)
    torch_net = IndexFillModule()
    out = torch_net(x, params)
    out.backward(grad)
    dx = x.grad
    return dx


def index_fill_forward_func(x, dim, index, value):
    """MindSpore forward function wrapper."""
    return x.index_fill(dim, index, value)


def index_fill_backward_func(x, dim, index, value):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(index_fill_forward_func, (0,))(
        x, dim, index, value)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_fill_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function index_fill.
    Expectation: expect correct result.
    """
    x = generate_random_input((3, 4, 5), np.float32)
    dtype = np.float32
    dim = 1
    index = [0, 2]
    value = -1.0
    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_index = torch.tensor(index, dtype=torch.int64)
    params = IndexFillParams(dim, torch_index, value)
    expect = generate_expect_forward_output(torch_x, params)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = None
    if np.issubdtype(dtype, np.floating):
        expect_grad = generate_expect_backward_output(
            torch_x, params, torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    ms_index = ms.tensor(index, dtype=ms.int32)
    output_grad = None
    if mode == 'pynative':
        output = index_fill_forward_func(ms_x, dim, ms_index, value)
        if np.issubdtype(dtype, np.floating):
            output_grad = index_fill_backward_func(
                ms_x, dim, ms_index, value)
    else:
        output = (jit(index_fill_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, value)
        if np.issubdtype(dtype, np.floating):
            output_grad = (jit(index_fill_backward_func,
                               backend="ms_backend", jit_level="O0"))(
                ms_x, dim, ms_index, value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    if np.issubdtype(dtype, np.floating):
        allclose_nparray(expect_grad.detach().numpy(),
                         output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dim', [0, 1, 2, -1])
def test_index_fill_different_dims(mode, dim):
    """
    Feature: dim parameter coverage for index_fill operator.
    Description: test index_fill with different dimensions.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Create shape that works for different dims
    shape = (3, 4, 5)
    x = generate_random_input(shape, np.float32)
    dim_val = dim
    # Adjust index based on dimension
    if dim in (0, -3):
        index = [0, 2]
    elif dim in (1, -2):
        index = [1, 3]
    else:  # dim == 2 or dim == -1
        index = [0, 4]
    value = -5.0

    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_index = torch.tensor(index, dtype=torch.int64)
    params = IndexFillParams(dim_val, torch_index, value)
    expect = generate_expect_forward_output(torch_x, params)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, params, torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    ms_index = ms.tensor(index, dtype=ms.int32)

    if mode == 'pynative':
        output = index_fill_forward_func(ms_x, dim_val, ms_index, value)
        output_grad = index_fill_backward_func(
            ms_x, dim_val, ms_index, value)
    else:
        output = (jit(index_fill_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim_val, ms_index, value)
        output_grad = (jit(index_fill_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x, dim_val, ms_index, value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('value', [0.0, 1.0, -1.0, 100.0, -100.0, 3.14159])
def test_index_fill_different_values(mode, value):
    """
    Feature: value parameter coverage for index_fill operator.
    Description: test index_fill with different fill values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4, 5), np.float32)
    dim = 1
    index = [0, 2]

    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_index = torch.tensor(index, dtype=torch.int64)
    params = IndexFillParams(dim, torch_index, value)
    expect = generate_expect_forward_output(torch_x, params)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, params, torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    ms_index = ms.tensor(index, dtype=ms.int32)

    if mode == 'pynative':
        output = index_fill_forward_func(ms_x, dim, ms_index, value)
        output_grad = index_fill_backward_func(
            ms_x, dim, ms_index, value)
    else:
        output = (jit(index_fill_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, value)
        output_grad = (jit(index_fill_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x, dim, ms_index, value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'large', 'small'])
def test_index_fill_special_values(mode, special_type):
    """
    Feature: special value handling for index_fill operator.
    Description: test index_fill with inf, nan, zero, large values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4, 5), np.float32)
    dim = 1
    index = [0, 2]
    fill_value = float(generate_special_input((1,), np.float32, special_type)[0])

    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_index = torch.tensor(index, dtype=torch.int64)
    params = IndexFillParams(dim, torch_index, fill_value)
    expect = generate_expect_forward_output(torch_x, params)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, params, torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    ms_index = ms.tensor(index, dtype=ms.int32)

    if mode == 'pynative':
        output = index_fill_forward_func(ms_x, dim, ms_index, fill_value)
        output_grad = index_fill_backward_func(
            ms_x, dim, ms_index, fill_value)
    else:
        output = (jit(index_fill_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, fill_value)
        output_grad = (jit(index_fill_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x, dim, ms_index, fill_value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_fill_empty_index(mode):
    """
    Feature: empty index handling for index_fill operator.
    Description: test index_fill with empty index.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4, 5), np.float32)
    dim = 1
    index = []
    value = 0.0

    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_index = torch.tensor(index, dtype=torch.int64)
    params = IndexFillParams(dim, torch_index, value)
    expect = generate_expect_forward_output(torch_x, params)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, params, torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    ms_index = ms.tensor(index, dtype=ms.int32)

    if mode == 'pynative':
        output = index_fill_forward_func(ms_x, dim, ms_index, value)
        output_grad = index_fill_backward_func(
            ms_x, dim, ms_index, value)
    else:
        output = (jit(index_fill_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, value)
        output_grad = (jit(index_fill_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x, dim, ms_index, value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_fill_single_index(mode):
    """
    Feature: single index handling for index_fill operator.
    Description: test index_fill with single element index.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4, 5), np.float32)
    dim = 1
    index = [1]
    value = 999.0

    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_index = torch.tensor(index, dtype=torch.int64)
    params = IndexFillParams(dim, torch_index, value)
    expect = generate_expect_forward_output(torch_x, params)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, params, torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    ms_index = ms.tensor(index, dtype=ms.int32)

    if mode == 'pynative':
        output = index_fill_forward_func(ms_x, dim, ms_index, value)
        output_grad = index_fill_backward_func(
            ms_x, dim, ms_index, value)
    else:
        output = (jit(index_fill_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, value)
        output_grad = (jit(index_fill_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x, dim, ms_index, value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_fill_non_contiguous(mode):
    """
    Feature: non-contiguous input support for index_fill operator.
    Description: test index_fill with transposed (non-contiguous) inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Create inputs, then transpose to make non-contiguous
    x = generate_random_input((3, 4, 5), np.float32)
    x_t = np.swapaxes(x, 0, 2)  # (5, 4, 3)
    dim = 1
    index = [1, 3]
    value = -10.0

    torch_x = torch.tensor(x_t, dtype=torch.float32)
    torch_index = torch.tensor(index, dtype=torch.int64)
    params = IndexFillParams(dim, torch_index, value)
    expect = generate_expect_forward_output(torch_x, params)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, params, torch.Tensor(grad))

    ms_x = ms.Tensor(x_t)
    ms_index = ms.tensor(index, dtype=ms.int32)

    if mode == 'pynative':
        output = index_fill_forward_func(ms_x, dim, ms_index, value)
        output_grad = index_fill_backward_func(
            ms_x, dim, ms_index, value)
    else:
        output = (jit(index_fill_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, value)
        output_grad = (jit(index_fill_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x, dim, ms_index, value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_fill_1d_to_8d(mode):
    """
    Feature: 1D-8D input coverage for index_fill operator.
    Description: test index_fill with various input ranks.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    test_module = IndexFillModule()
    for rank in range(1, 9):
        if rank == 1:
            shape = (5,)
            dim = 0
            index = [0, 2, 4]
        elif rank == 2:
            shape = (3, 4)
            dim = 1
            index = [0, 2]
        else:
            shape = (2, 3) + (2,) * (rank - 2)
            dim = 1
            index = [0]

        x = generate_random_input(shape, np.float32)
        value = 42.0

        torch_x = torch.tensor(x, dtype=torch.float32)
        torch_index = torch.tensor(index, dtype=torch.int64)
        params = IndexFillParams(dim, torch_index, value)
        expect = test_module(torch_x, params)
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, params, torch.Tensor(grad))

        ms_x = ms.Tensor(x)
        ms_index = ms.tensor(index, dtype=ms.int32)

        if mode == 'pynative':
            output = index_fill_forward_func(ms_x, dim, ms_index, value)
            output_grad = index_fill_backward_func(
                ms_x, dim, ms_index, value)
        else:
            output = (jit(index_fill_forward_func, backend="ms_backend",
                          jit_level="O0"))(ms_x, dim, ms_index, value)
            output_grad = (jit(index_fill_backward_func, backend="ms_backend",
                               jit_level="O0"))(ms_x, dim, ms_index, value)

        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_fill_dynamic_shape(mode):
    """
    Feature: dynamic shape support for index_fill operator.
    Description: test index_fill with varying input shapes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    for width in [1, 3, 7, 16]:
        x = generate_random_input((2, width, 4), np.float32)
        dim = 1
        if width == 1:
            index = [0]
        else:
            index = [0, 1]
        value = 1.0

        torch_x = torch.tensor(x, dtype=torch.float32)
        torch_index = torch.tensor(index, dtype=torch.int64)
        params = IndexFillParams(dim, torch_index, value)
        expect = generate_expect_forward_output(torch_x, params)
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, params, torch.Tensor(grad))

        ms_x = ms.Tensor(x)
        ms_index = ms.tensor(index, dtype=ms.int32)

        if mode == 'pynative':
            output = index_fill_forward_func(ms_x, dim, ms_index, value)
            output_grad = index_fill_backward_func(
                ms_x, dim, ms_index, value)
        else:
            output = (jit(index_fill_forward_func, backend="ms_backend",
                          jit_level="O0"))(ms_x, dim, ms_index, value)
            output_grad = (jit(index_fill_backward_func, backend="ms_backend",
                               jit_level="O0"))(ms_x, dim, ms_index, value)

        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('batch', [8, 16, 32])
def test_index_fill_vmap(batch):
    """
    Feature: vmap support for index_fill operator.
    Description: test index_fill with vmap batching.
    Expectation: results match PyTorch implementation per batch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x = generate_random_input((batch, 3, 4), np.float32)
    dim = 1
    index = [0, 2]
    value = -1.0
    ms_index = ms.tensor(index, dtype=ms.int32)
    torch_index = torch.tensor(index, dtype=torch.int64)

    def index_fill_func(a):
        return a.index_fill(dim, ms_index, value)

    vmapped = vmap(index_fill_func, in_axes=0)
    ms_output = vmapped(ms.Tensor(x)).asnumpy()

    grad_fn = ops.grad(lambda a: vmapped(a).sum(), (0,))
    ms_grad = grad_fn(ms.Tensor(x)).asnumpy()

    pt_outputs = []
    pt_x_list = []
    for i in range(batch):
        pt_x = torch.tensor(x[i], dtype=torch.float32, requires_grad=True)
        pt_x_list.append(pt_x)
        pt_outputs.append(torch.index_fill(pt_x, dim, torch_index, value))
    expect = torch.stack(pt_outputs, dim=0)
    allclose_nparray(expect.detach().numpy(), ms_output, equal_nan=True)
    expect.sum().backward()
    expect_grad = torch.stack([pt_x.grad for pt_x in pt_x_list], dim=0)
    allclose_nparray(expect_grad.detach().numpy(), ms_grad, equal_nan=True)
