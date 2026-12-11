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
""" index_add_ op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, jit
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
        x[0] = np.inf
        if x.size > 1:
            x[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.nan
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


def generate_expect_forward_output(x, dim, index, source, alpha):
    """Generate test data."""
    x = x * 1
    x.index_add_(dim, index, source, alpha=alpha)
    return x


class InplaceReluModule(torch.nn.Module):
    """Torch module used to generate reference outputs for index_add_."""
    def forward(self, x, dim, index, source, alpha):
        """Helper function."""
        x = x * 1
        return x.index_add_(dim, index, source, alpha=alpha)


def generate_expect_backward_output(x, dim, index, source, alpha, grad):
    """Generate test data."""
    x.requires_grad = True
    torch_net = InplaceReluModule()
    out = torch_net(x, dim, index, source, alpha)
    out.backward(grad)
    dx = x.grad
    return dx


def index_add__forward_func(x, dim, index, source, alpha):
    """MindSpore forward function wrapper."""
    x = x * 1
    x.index_add_(dim, index, source, alpha=alpha)
    return x


def index_add__backward_func(x, dim, index, source, alpha):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(index_add__forward_func, (0,))(
        x, dim, index, source, alpha)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_add__std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function index_add_.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    source = generate_random_input((2, 2, 4), np.float32)
    dim = 1
    index = [0, 2]
    alpha = 2
    expect = generate_expect_forward_output(
        torch.Tensor(x), dim, torch.tensor(index, dtype=torch.int32),
        torch.Tensor(source), alpha)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), dim, torch.tensor(index, dtype=torch.int32),
        torch.Tensor(source), alpha, torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = index_add__forward_func(
            ms.Tensor(x), dim, ms.tensor(index, dtype=ms.int32),
            ms.Tensor(source), alpha)
        output_grad = index_add__backward_func(
            ms.Tensor(x), dim, ms.tensor(index, dtype=ms.int32),
            ms.Tensor(source), alpha)
    else:
        output = (jit(index_add__forward_func, backend="ms_backend",
                      jit_level="O0"))(
            ms.Tensor(x), dim, ms.tensor(index, dtype=ms.int32),
            ms.Tensor(source), alpha)
        output_grad = (jit(index_add__backward_func, backend="ms_backend",
                           jit_level="O0"))(
            ms.Tensor(x), dim, ms.tensor(index, dtype=ms.int32),
            ms.Tensor(source), alpha)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64
])
def test_index_add__dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for index_add_ operator.
    Description: test index_add_ with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4), dtype)
    source = generate_random_input((3, 2), dtype)
    dim = 1
    index = [0, 2]
    alpha = 2
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64
    }
    torch_x = torch.tensor(x,
                           dtype=torch_dtype_map.get(dtype,
                                                     torch.float32))
    torch_source = torch.tensor(
        source, dtype=torch_dtype_map.get(dtype, torch.float32))
    torch_index = torch.tensor(index, dtype=torch.int32)
    expect = generate_expect_forward_output(torch_x, dim, torch_index,
                                            torch_source, alpha)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    if np.issubdtype(dtype, np.floating):
        expect_grad = generate_expect_backward_output(
            torch_x, dim, torch_index, torch_source, alpha,
            torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    ms_source = ms.Tensor(source)
    ms_index = ms.tensor(index, dtype=ms.int32)
    output_grad = None
    if mode == 'pynative':
        output = index_add__forward_func(ms_x, dim, ms_index,
                                         ms_source, alpha)
        if np.issubdtype(dtype, np.floating):
            output_grad = index_add__backward_func(
                ms_x, dim, ms_index, ms_source, alpha)
    else:
        output = (jit(index_add__forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, ms_source,
                                       alpha)
        if np.issubdtype(dtype, np.floating):
            output_grad = (jit(index_add__backward_func,
                               backend="ms_backend", jit_level="O0"))(
                ms_x, dim, ms_index, ms_source, alpha)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    if np.issubdtype(dtype, np.floating):
        allclose_nparray(expect_grad.detach().numpy(),
                         output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dim', [0, 1, 2, -1])
def test_index_add__different_dims(mode, dim):
    """
    Feature: dim parameter coverage for index_add_ operator.
    Description: test index_add_ with different dimensions.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    # Adjust source shape based on dim
    if dim in (0, -3):
        source = generate_random_input((1, 3, 4), np.float32)
        index = [0]
    elif dim in (1, -2):
        source = generate_random_input((2, 2, 4), np.float32)
        index = [0, 2]
    else:  # dim == 2 or dim == -1
        source = generate_random_input((2, 3, 2), np.float32)
        index = [1, 3]
    alpha = 1.0

    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_source = torch.tensor(source, dtype=torch.float32)
    torch_index = torch.tensor(index, dtype=torch.int32)
    expect = generate_expect_forward_output(torch_x, dim, torch_index,
                                            torch_source, alpha)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, dim, torch_index, torch_source, alpha,
        torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    ms_source = ms.Tensor(source)
    ms_index = ms.tensor(index, dtype=ms.int32)
    if mode == 'pynative':
        output = index_add__forward_func(ms_x, dim, ms_index,
                                         ms_source, alpha)
        output_grad = index_add__backward_func(
            ms_x, dim, ms_index, ms_source, alpha)
    else:
        output = (jit(index_add__forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, ms_source,
                                       alpha)
        output_grad = (jit(index_add__backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x, dim, ms_index,
                                            ms_source, alpha)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('alpha', [0.5, 1.0, 2.0, -1.0])
def test_index_add__different_alphas(mode, alpha):
    """
    Feature: alpha parameter coverage for index_add_ operator.
    Description: test index_add_ with different alpha values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    source = generate_random_input((2, 2, 4), np.float32)
    dim = 1
    index = [0, 2]

    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_source = torch.tensor(source, dtype=torch.float32)
    torch_index = torch.tensor(index, dtype=torch.int32)
    expect = generate_expect_forward_output(torch_x, dim, torch_index,
                                            torch_source, alpha)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, dim, torch_index, torch_source, alpha,
        torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    ms_source = ms.Tensor(source)
    ms_index = ms.tensor(index, dtype=ms.int32)
    if mode == 'pynative':
        output = index_add__forward_func(ms_x, dim, ms_index,
                                         ms_source, alpha)
        output_grad = index_add__backward_func(
            ms_x, dim, ms_index, ms_source, alpha)
    else:
        output = (jit(index_add__forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, ms_source,
                                       alpha)
        output_grad = (jit(index_add__backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x, dim, ms_index,
                                            ms_source, alpha)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type',
                         ['inf', 'nan', 'zero', 'large', 'small'])
def test_index_add__special_values(mode, special_type):
    """
    Feature: special value handling for index_add_ operator.
    Description: test index_add_ with inf, nan, zero, large values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    source = generate_special_input((2, 2, 4), np.float32, special_type)
    dim = 1
    index = [0, 2]
    alpha = 1.0

    expect = generate_expect_forward_output(torch.Tensor(x), dim,
                                            torch.tensor(index,
                                                         dtype=torch.int32),
                                            torch.Tensor(source), alpha)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), dim, torch.tensor(index, dtype=torch.int32),
        torch.Tensor(source), alpha, torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    ms_source = ms.Tensor(source)
    ms_index = ms.tensor(index, dtype=ms.int32)
    if mode == 'pynative':
        output = index_add__forward_func(ms_x, dim, ms_index,
                                         ms_source, alpha)
        output_grad = index_add__backward_func(
            ms_x, dim, ms_index, ms_source, alpha)
    else:
        output = (jit(index_add__forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, ms_source,
                                       alpha)
        output_grad = (jit(index_add__backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x, dim, ms_index,
                                            ms_source, alpha)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_add__empty_index(mode):
    """
    Feature: empty index handling for index_add_ operator.
    Description: test index_add_ with empty index.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    source = generate_random_input((2, 0, 4), np.float32)
    dim = 1
    index = []
    alpha = 1.0

    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_source = torch.tensor(source, dtype=torch.float32)
    torch_index = torch.tensor(index, dtype=torch.int32)
    expect = generate_expect_forward_output(torch_x, dim, torch_index,
                                            torch_source, alpha)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, dim, torch_index, torch_source, alpha,
        torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    ms_source = ms.Tensor(source)
    ms_index = ms.tensor(index, dtype=ms.int32)
    if mode == 'pynative':
        output = index_add__forward_func(ms_x, dim, ms_index,
                                         ms_source, alpha)
        output_grad = index_add__backward_func(
            ms_x, dim, ms_index, ms_source, alpha)
    else:
        output = (jit(index_add__forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, ms_source,
                                       alpha)
        output_grad = (jit(index_add__backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x, dim, ms_index,
                                            ms_source, alpha)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)
