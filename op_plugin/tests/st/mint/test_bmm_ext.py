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
""" bmm op test case """
# pylint: disable=unused-variable
# pylint: disable=W0622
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


def generate_expect_forward_output(input, mat2):
    """Generate test data."""
    return torch.bmm(input, mat2)


def generate_expect_backward_output(input, mat2, grad):
    """Generate test data."""
    input.requires_grad = True
    out = torch.bmm(input, mat2)
    out.backward(grad)
    dx = input.grad
    return dx


def bmm_forward_func(input, mat2):
    """MindSpore forward function wrapper."""
    return mint.bmm(input, mat2)


def bmm_backward_func(input, mat2):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(bmm_forward_func, (0,))(input, mat2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_bmm_ext_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function bmm_ext.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    mat2 = generate_random_input((2, 4, 5), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x),
                                            torch.Tensor(mat2))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(mat2), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = bmm_forward_func(ms.Tensor(x), ms.Tensor(mat2))
        output_grad = bmm_backward_func(ms.Tensor(x), ms.Tensor(mat2))
    else:
        output = (jit(bmm_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(mat2))
        output_grad = (jit(bmm_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), ms.Tensor(mat2))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_bmm_ext_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for bmm_ext operator.
    Description: test bmm_ext with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input((2, 3, 4), dtype)
    mat2 = generate_random_input((2, 4, 5), dtype)
    torch_dtype_map = {np.float32: torch.float32,
                       np.float64: torch.float64}
    torch_x = torch.tensor(x,
                           dtype=torch_dtype_map.get(dtype,
                                                     torch.float32))
    torch_mat2 = torch.tensor(mat2,
                              dtype=torch_dtype_map.get(dtype,
                                                        torch.float32))
    expect = generate_expect_forward_output(torch_x, torch_mat2)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = bmm_forward_func(ms.Tensor(x), ms.Tensor(mat2))
    else:
        output = (jit(bmm_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(mat2))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [1, 4, 8])
def test_bmm_ext_batch_sizes(mode, batch_size):
    """
    Feature: batch size coverage for bmm_ext operator.
    Description: test bmm_ext with different batch sizes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x = generate_random_input((batch_size, 3, 4), np.float32)
    mat2 = generate_random_input((batch_size, 4, 5), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_mat2 = torch.tensor(mat2, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, torch_mat2)

    if mode == 'pynative':
        output = bmm_forward_func(ms.Tensor(x), ms.Tensor(mat2))
    else:
        output = (jit(bmm_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(mat2))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('matrix_size', [
    (2, 2),
    (3, 5),
    (10, 8),
    (1, 10),
])
def test_bmm_ext_matrix_sizes(mode, matrix_size):
    """
    Feature: matrix size coverage for bmm_ext operator.
    Description: test bmm_ext with different matrix dimensions.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    m, n = matrix_size
    k = 4
    x = generate_random_input((3, m, k), np.float32)
    mat2 = generate_random_input((3, k, n), np.float32)
    torch_x = torch.tensor(x, dtype=torch.float32)
    torch_mat2 = torch.tensor(mat2, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, torch_mat2)

    if mode == 'pynative':
        output = bmm_forward_func(ms.Tensor(x), ms.Tensor(mat2))
    else:
        output = (jit(bmm_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(mat2))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_bmm_ext_non_contiguous(mode):
    """
    Feature: non-contiguous input support for bmm_ext operator.
    Description: test bmm_ext with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((3, 2, 4), dtype)
    mat2 = generate_random_input((3, 4, 5), dtype)

    # Create non-contiguous tensors by transposing batch and row dimensions
    pt_x_base = torch.tensor(x, requires_grad=True, dtype=torch.float32)
    pt_x = pt_x_base.transpose(0, 1).transpose(0, 1)
    pt_mat2 = torch.tensor(mat2, dtype=torch.float32)

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    ms_x = mint.transpose(ms_x, 0, 1)
    ms_mat2 = ms.Tensor(mat2)

    # Forward test
    expect = generate_expect_forward_output(pt_x, pt_mat2)
    output = bmm_forward_func(ms_x, ms_mat2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)

    # Backward test
    grad = generate_ones_grad(expect.shape, dtype)
    expect.backward(torch.tensor(grad, dtype=torch.float32))
    expect_grad = pt_x_base.grad
    output_grad = bmm_backward_func(ms_x, ms_mat2)
    allclose_nparray(expect_grad.numpy(), output_grad.asnumpy(),
                     equal_nan=True)
