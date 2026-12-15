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
""" acos op test case """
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
    return torch.acos(x)


def generate_expect_backward_output(x, grad):
    """Generate test data."""
    x.requires_grad = True
    out = torch.acos(x)
    out.backward(grad)
    dx = x.grad
    return dx


def acos_forward_func(x):
    """MindSpore forward function wrapper."""
    return mint.acos(x)


def acos_backward_func(x):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(acos_forward_func, (0,))(x)


def get_acos_callables(mode):
    """Get MindSpore callables for different execution modes.

    In KBK mode, the callables must be invoked via jit wrapping.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        return acos_forward_func, acos_backward_func
    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    forward = jit(acos_forward_func, backend="ms_backend", jit_level="O0")
    backward = jit(acos_backward_func, backend="ms_backend", jit_level="O0")
    return forward, backward


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_acos_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function acos.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad))

    forward, backward = get_acos_callables(mode)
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
def test_acos_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for acos operator.
    Description: test acos with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    forward, backward = get_acos_callables(mode)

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
def test_acos_dimensions(mode, shape):
    """
    Feature: dimension coverage for acos operator.
    Description: test acos with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    forward, backward = get_acos_callables(mode)

    dtype = np.float32
    x = generate_random_input(shape, dtype)
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x)
    grad = generate_ones_grad(expect.shape, dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch_grad)
    ms_x = ms.Tensor(x, dtype=ms.float32)
    output = forward(ms_x)
    output_grad = backward(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_acos_special_values(mode):
    """
    Feature: special value handling for acos operator.
    Description: test acos with boundary values (-1, 1) and edge values.
    Expectation: results match PyTorch implementation.
    """
    forward, _ = get_acos_callables(mode)

    # Test boundary values for acos (valid range is [-1, 1])
    x = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))
    ms_x = ms.Tensor(x)
    output = forward(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_acos_empty_tensor(mode):
    """
    Feature: empty tensor handling for acos operator.
    Description: test acos with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    forward, _ = get_acos_callables(mode)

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
@pytest.mark.parametrize('batch_size', [8, 16, 32])
def test_acos_vmap(mode, batch_size):
    """
    Feature: vmap support for acos operator.
    Description: test acos with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 2, 3), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    vmap_acos = vmap(acos_forward_func, in_axes=0)
    if mode != 'pynative':
        vmap_acos = jit(vmap_acos, backend="ms_backend", jit_level="O0")
    ms_x = ms.Tensor(x)
    output = vmap_acos(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_acos_dynamic_shape(mode):
    """
    Feature: dynamic shape support for acos operator.
    Description: test acos with dynamic shape inputs.
    Expectation: results match PyTorch implementation.
    """
    forward, _ = get_acos_callables(mode)

    base_shapes = [(None, 3), (5, None), (None, None)]
    for dynamic_shape in base_shapes:
        concrete_shape = tuple(
            np.random.randint(1, 6) if dim is None else dim
            for dim in dynamic_shape
        )
        x_np = generate_random_input(concrete_shape, np.float32)
        x_torch = torch.Tensor(x_np)
        expect = generate_expect_forward_output(x_torch)
        x_ms = ms.Tensor(x_np)
        output = forward(x_ms)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_acos_non_contiguous(mode):
    """
    Feature: non-contiguous input support for acos operator.
    Description: test acos with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    forward, _ = get_acos_callables(mode)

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
