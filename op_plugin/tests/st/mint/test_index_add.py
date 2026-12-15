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
# pylint: disable=unused-variable
""" index_add op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, jit, mint, vmap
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


class IndexAddParams:
    """Parameter bundle for index_add expect functions."""
    def __init__(self, dim, index, alpha):
        self.dim = dim
        self.index = index
        self.alpha = alpha


def generate_expect_forward_output(x, params, source):
    """Generate test data using torch.index_add (non-inplace)."""
    return torch.index_add(x, params.dim, params.index, source, alpha=params.alpha)


class IndexAddModule(torch.nn.Module):
    """Torch module used to generate reference outputs for index_add."""
    def forward(self, x, params, source):
        """Helper function."""
        return torch.index_add(x, params.dim, params.index, source, alpha=params.alpha)


def generate_expect_backward_output(x, params, source, grad):
    """Generate test data."""
    x = x.clone().detach().requires_grad_(True)
    torch_net = IndexAddModule()
    out = torch_net(x, params, source)
    out.backward(grad)
    dx = x.grad
    return dx


def index_add_forward_func(x, dim, index, source, alpha):
    """MindSpore forward function wrapper."""
    return mint.index_add(x, dim, index, source, alpha=alpha)


def index_add_backward_func(x, dim, index, source, alpha):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(index_add_forward_func, (0,))(
        x, dim, index, source, alpha)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_add_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function index_add.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    source = generate_random_input((2, 2, 4), np.float32)
    dim = 1
    index = [0, 2]
    alpha = 2.0
    torch_index = torch.tensor(index, dtype=torch.int32)
    params = IndexAddParams(dim, torch_index, alpha)
    expect = generate_expect_forward_output(
        torch.Tensor(x), params, torch.Tensor(source))
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), params, torch.Tensor(source), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = index_add_forward_func(
            ms.Tensor(x), dim, ms.tensor(index, dtype=ms.int32),
            ms.Tensor(source), alpha)
        output_grad = index_add_backward_func(
            ms.Tensor(x), dim, ms.tensor(index, dtype=ms.int32),
            ms.Tensor(source), alpha)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        output = (jit(index_add_forward_func, backend="ms_backend",
                      jit_level="O0"))(
            ms.Tensor(x), dim, ms.tensor(index, dtype=ms.int32),
            ms.Tensor(source), alpha)
        output_grad = (jit(index_add_backward_func, backend="ms_backend",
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
def test_index_add_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for index_add operator.
    Description: test index_add with various dtypes.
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
    params = IndexAddParams(dim, torch_index, alpha)
    expect = generate_expect_forward_output(torch_x, params, torch_source)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = None
    if np.issubdtype(dtype, np.floating):
        expect_grad = generate_expect_backward_output(
            torch_x, params, torch_source, torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    ms_source = ms.Tensor(source)
    ms_index = ms.tensor(index, dtype=ms.int32)
    output_grad = None
    if mode == 'pynative':
        output = index_add_forward_func(ms_x, dim, ms_index,
                                         ms_source, alpha)
        if np.issubdtype(dtype, np.floating):
            output_grad = index_add_backward_func(
                ms_x, dim, ms_index, ms_source, alpha)
    else:
        output = (jit(index_add_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, ms_source,
                                       alpha)
        if np.issubdtype(dtype, np.floating):
            output_grad = (jit(index_add_backward_func,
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
def test_index_add_different_dims(mode, dim):
    """
    Feature: dim parameter coverage for index_add operator.
    Description: test index_add with different dimensions.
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
    params = IndexAddParams(dim, torch_index, alpha)
    expect = generate_expect_forward_output(torch_x, params, torch_source)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, params, torch_source, torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    ms_source = ms.Tensor(source)
    ms_index = ms.tensor(index, dtype=ms.int32)
    if mode == 'pynative':
        output = index_add_forward_func(ms_x, dim, ms_index,
                                         ms_source, alpha)
        output_grad = index_add_backward_func(
            ms_x, dim, ms_index, ms_source, alpha)
    else:
        output = (jit(index_add_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, ms_source,
                                       alpha)
        output_grad = (jit(index_add_backward_func, backend="ms_backend",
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
def test_index_add_different_alphas(mode, alpha):
    """
    Feature: alpha parameter coverage for index_add operator.
    Description: test index_add with different alpha values.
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
    params = IndexAddParams(dim, torch_index, alpha)
    expect = generate_expect_forward_output(torch_x, params, torch_source)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, params, torch_source, torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    ms_source = ms.Tensor(source)
    ms_index = ms.tensor(index, dtype=ms.int32)
    if mode == 'pynative':
        output = index_add_forward_func(ms_x, dim, ms_index,
                                         ms_source, alpha)
        output_grad = index_add_backward_func(
            ms_x, dim, ms_index, ms_source, alpha)
    else:
        output = (jit(index_add_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, ms_source,
                                       alpha)
        output_grad = (jit(index_add_backward_func, backend="ms_backend",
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
def test_index_add_special_values(mode, special_type):
    """
    Feature: special value handling for index_add operator.
    Description: test index_add with inf, nan, zero, large values.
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

    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_source = torch.tensor(source, dtype=torch.float32)
    torch_index = torch.tensor(index, dtype=torch.int32)
    params = IndexAddParams(dim, torch_index, alpha)
    expect = generate_expect_forward_output(torch_x, params, torch_source)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, params, torch_source, torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    ms_source = ms.Tensor(source)
    ms_index = ms.tensor(index, dtype=ms.int32)
    if mode == 'pynative':
        output = index_add_forward_func(ms_x, dim, ms_index,
                                         ms_source, alpha)
        output_grad = index_add_backward_func(
            ms_x, dim, ms_index, ms_source, alpha)
    else:
        output = (jit(index_add_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, ms_source,
                                       alpha)
        output_grad = (jit(index_add_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x, dim, ms_index,
                                            ms_source, alpha)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_add_empty_index(mode):
    """
    Feature: empty index handling for index_add operator.
    Description: test index_add with empty index.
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
    params = IndexAddParams(dim, torch_index, alpha)
    expect = generate_expect_forward_output(torch_x, params, torch_source)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, params, torch_source, torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    ms_source = ms.Tensor(source)
    ms_index = ms.tensor(index, dtype=ms.int32)
    if mode == 'pynative':
        output = index_add_forward_func(ms_x, dim, ms_index,
                                         ms_source, alpha)
        output_grad = index_add_backward_func(
            ms_x, dim, ms_index, ms_source, alpha)
    else:
        output = (jit(index_add_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, ms_source,
                                       alpha)
        output_grad = (jit(index_add_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x, dim, ms_index,
                                            ms_source, alpha)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_add_empty_tensor(mode):
    """
    Feature: empty tensor handling for index_add operator.
    Description: test index_add with empty x tensor.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((0, 3, 4), np.float32)
    source = generate_random_input((0, 2, 4), np.float32)
    dim = 1
    index = [0, 2]
    alpha = 1.0

    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_source = torch.tensor(source, dtype=torch.float32)
    torch_index = torch.tensor(index, dtype=torch.int32)
    params = IndexAddParams(dim, torch_index, alpha)
    expect = generate_expect_forward_output(torch_x, params, torch_source)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, params, torch_source, torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    ms_source = ms.Tensor(source)
    ms_index = ms.tensor(index, dtype=ms.int32)
    if mode == 'pynative':
        output = index_add_forward_func(ms_x, dim, ms_index, ms_source, alpha)
        output_grad = index_add_backward_func(ms_x, dim, ms_index, ms_source, alpha)
    else:
        output = (jit(index_add_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, ms_source, alpha)
        output_grad = (jit(index_add_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x, dim, ms_index, ms_source, alpha)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_add_non_contiguous(mode):
    """
    Feature: non-contiguous input support for index_add operator.
    Description: test index_add with transposed (non-contiguous) inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Create inputs, then transpose to make non-contiguous
    # Original: x=(2, 4, 3), source=(2, 2, 3), dim=1, index has 2 elements
    # After swapaxes(0,2): x_t=(3, 4, 2), source_t=(3, 2, 2)
    x = generate_random_input((2, 4, 3), np.float32)
    source = generate_random_input((2, 2, 3), np.float32)
    x_t = np.swapaxes(x, 0, 2)  # (3, 4, 2)
    source_t = np.swapaxes(source, 0, 2)  # (3, 2, 2)
    dim = 1
    index = [0, 2]
    alpha = 1.0

    torch_x = torch.tensor(x_t, dtype=torch.float32)
    torch_source = torch.tensor(source_t, dtype=torch.float32)
    torch_index = torch.tensor(index, dtype=torch.int32)
    params = IndexAddParams(dim, torch_index, alpha)
    expect = generate_expect_forward_output(torch_x, params, torch_source)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, params, torch_source, torch.Tensor(grad))

    ms_x = ms.Tensor(x_t)
    ms_source = ms.Tensor(source_t)
    ms_index = ms.tensor(index, dtype=ms.int32)
    if mode == 'pynative':
        output = index_add_forward_func(ms_x, dim, ms_index, ms_source, alpha)
        output_grad = index_add_backward_func(
            ms_x, dim, ms_index, ms_source, alpha)
    else:
        output = (jit(index_add_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, ms_source, alpha)
        output_grad = (jit(index_add_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x, dim, ms_index, ms_source, alpha)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_add_1d_to_8d(mode):
    """
    Feature: 1D-8D input coverage for index_add operator.
    Description: test index_add with various input ranks.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    test_module = IndexAddModule()
    for rank in range(1, 9):
        shape = (3,) if rank == 1 else (2, 3) + (2,) * (rank - 2)
        dim = 0 if rank == 1 else 1
        index = [0, 2]
        alpha = 1.0

        x = generate_random_input(shape, np.float32)
        source_shape = list(shape)
        source_shape[dim] = len(index)
        source = generate_random_input(tuple(source_shape), np.float32)

        torch_x = torch.tensor(x, dtype=torch.float32)
        torch_source = torch.tensor(source, dtype=torch.float32)
        torch_index = torch.tensor(index, dtype=torch.int32)
        params = IndexAddParams(dim, torch_index, alpha)
        expect = test_module(torch_x, params, torch_source)
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, params, torch_source, torch.Tensor(grad))

        ms_x = ms.Tensor(x)
        ms_source = ms.Tensor(source)
        ms_index = ms.tensor(index, dtype=ms.int32)
        if mode == 'pynative':
            output = index_add_forward_func(ms_x, dim, ms_index, ms_source, alpha)
            output_grad = index_add_backward_func(ms_x, dim, ms_index, ms_source, alpha)
        else:
            output = (jit(index_add_forward_func, backend="ms_backend",
                          jit_level="O0"))(ms_x, dim, ms_index, ms_source, alpha)
            output_grad = (jit(index_add_backward_func, backend="ms_backend",
                               jit_level="O0"))(ms_x, dim, ms_index, ms_source, alpha)

        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_add_implicit_index_cast(mode):
    """
    Feature: implicit index type conversion.
    Description: test index_add with python list index.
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
    alpha = 1

    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_source = torch.tensor(source, dtype=torch.float32)
    torch_index = torch.tensor(index, dtype=torch.int32)
    params = IndexAddParams(dim, torch_index, alpha)
    expect = generate_expect_forward_output(torch_x, params, torch_source)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, params, torch_source, torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    ms_source = ms.Tensor(source)
    ms_index = ms.tensor(index, dtype=ms.int32)
    if mode == 'pynative':
        output = index_add_forward_func(ms_x, dim, ms_index, ms_source, alpha)
        output_grad = index_add_backward_func(
            ms_x, dim, ms_index, ms_source, alpha)
    else:
        output = (jit(index_add_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x, dim, ms_index, ms_source, alpha)
        output_grad = (jit(index_add_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x, dim, ms_index, ms_source, alpha)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_add_dynamic_shape(mode):
    """
    Feature: dynamic shape support for index_add operator.
    Description: test index_add with varying input shapes.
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
        source = generate_random_input((2, len(index), 4), np.float32)
        alpha = 1.0

        torch_x = torch.tensor(x, dtype=torch.float32)
        torch_source = torch.tensor(source, dtype=torch.float32)
        torch_index = torch.tensor(index, dtype=torch.int32)
        params = IndexAddParams(dim, torch_index, alpha)
        expect = generate_expect_forward_output(torch_x, params, torch_source)
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, params, torch_source, torch.Tensor(grad))

        ms_x = ms.Tensor(x)
        ms_source = ms.Tensor(source)
        ms_index = ms.tensor(index, dtype=ms.int32)
        if mode == 'pynative':
            output = index_add_forward_func(ms_x, dim, ms_index, ms_source, alpha)
            output_grad = index_add_backward_func(
                ms_x, dim, ms_index, ms_source, alpha)
        else:
            output = (jit(index_add_forward_func, backend="ms_backend",
                          jit_level="O0"))(ms_x, dim, ms_index, ms_source, alpha)
            output_grad = (jit(index_add_backward_func, backend="ms_backend",
                               jit_level="O0"))(ms_x, dim, ms_index, ms_source, alpha)

        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('batch', [8, 16, 32])
def test_index_add_vmap(batch):
    """
    Feature: vmap support for index_add operator.
    Description: test index_add with vmap batching.
    Expectation: results match PyTorch implementation per batch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x = generate_random_input((batch, 2, 3), np.float32)
    source = generate_random_input((batch, 2, 2), np.float32)
    dim = 1
    index = [0, 2]
    alpha = 1.0
    ms_index = ms.tensor(index, dtype=ms.int32)
    torch_index = torch.tensor(index, dtype=torch.int32)

    def index_add_func(a, b):
        return mint.index_add(a, dim, ms_index, b, alpha=alpha)

    vmapped = vmap(index_add_func, in_axes=0)
    ms_output = vmapped(ms.Tensor(x), ms.Tensor(source)).asnumpy()
    grad_fn = ops.grad(lambda a: vmapped(a, ms.Tensor(source)).sum(), (0,))
    ms_grad = grad_fn(ms.Tensor(x)).asnumpy()

    pt_outputs = []
    pt_x_list = []
    for i in range(batch):
        pt_x = torch.tensor(x[i], dtype=torch.float32, requires_grad=True)
        pt_source = torch.tensor(source[i], dtype=torch.float32)
        pt_x_list.append(pt_x)
        pt_outputs.append(torch.index_add(pt_x, dim, torch_index, pt_source, alpha=alpha))
    expect = torch.stack(pt_outputs, dim=0)
    allclose_nparray(expect.detach().numpy(), ms_output, equal_nan=True)
    expect.sum().backward()
    expect_grad = torch.stack([pt_x.grad for pt_x in pt_x_list], dim=0)
    allclose_nparray(expect_grad.detach().numpy(), ms_grad, equal_nan=True)
