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
""" clone op test case """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap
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
    return torch.clone(x)


def generate_expect_backward_output(x, grad):
    """Generate test data."""
    x.requires_grad = True
    out = torch.clone(x)
    out.backward(grad)
    dx = x.grad
    return dx


def clone_forward_func(x):
    """MindSpore forward function wrapper."""
    return mint.clone(x)


def clone_backward_func(x):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(clone_forward_func, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_clone_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function clone.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = clone_forward_func(ms.Tensor(x))
        output_grad = clone_backward_func(ms.Tensor(x))
    else:
        output = (jit(clone_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))
        output_grad = (jit(clone_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_clone_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for clone operator.
    Description: test clone with various dtypes.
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
        output = clone_forward_func(ms.Tensor(x))
    else:
        output = (jit(clone_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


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
def test_clone_dimensions(mode, shape):
    """
    Feature: dimension coverage for clone operator.
    Description: test clone with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x)

    if mode == 'pynative':
        output = clone_forward_func(ms.Tensor(x))
    else:
        output = (jit(clone_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_clone_empty_tensor(mode):
    """
    Feature: empty tensor support for clone operator.
    Description: test clone with empty tensors.
    Expectation: results match PyTorch implementation.
    """
    shapes = [(0,), (2, 0), (0, 3, 4)]

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    for shape in shapes:
        x = np.random.uniform(-1, 1, shape).astype(np.float32)
        torch_x = torch.tensor(x, dtype=torch.float32)
        expect = generate_expect_forward_output(torch_x)

        if mode == 'pynative':
            output = clone_forward_func(ms.Tensor(x))
        else:
            output = (jit(clone_forward_func, backend="ms_backend",
                          jit_level="O0"))(ms.Tensor(x))

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32])
def test_clone_vmap(mode, batch_size):
    """
    Feature: vmap support for clone operator.
    Description: test clone with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input((batch_size, 3, 4), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = torch.clone(torch_x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    vmap_clone = vmap(clone_forward_func, in_axes=0)
    if mode == 'KBK':
        vmap_clone = jit(vmap_clone, backend="ms_backend", jit_level="O0")
    output = vmap_clone(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_clone_non_contiguous(mode):
    """
    Feature: non-contiguous tensor support for clone operator.
    Description: test clone with non-contiguous tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x_base = generate_random_input((3, 4, 5), np.float32)
    ms_x_base = ms.Tensor(x_base)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    torch_x_base = torch.tensor(x_base, dtype=torch.float32)
    torch_x = torch.transpose(torch_x_base, 0, 1)
    expect = torch.clone(torch_x)

    if mode == 'pynative':
        output = clone_forward_func(ms_x)
    else:
        output = (jit(clone_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
