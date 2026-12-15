#!/usr/bin/env python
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
"""contiguous op test case"""
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, context, mint
from mindspore.ops.auto_generate import contiguous
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate random input data"""
    return np.random.uniform(-1, 1, size=shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate gradient input with all ones"""
    return np.ones(shape, dtype=dtype)


def generate_expect_forward_output(x):
    """Generate expected forward results using PyTorch"""
    return x.contiguous()


def generate_expect_backward_output(x, grad):
    """Generate expected backward results using PyTorch"""
    x = x.clone().requires_grad_(True)
    out = x.contiguous()
    out.backward(grad)
    dx = x.grad
    return dx


def contiguous_forward_func(x):
    """MindSpore forward function"""
    return contiguous(x)


def contiguous_backward_func(x):
    """MindSpore backward function"""
    def forward_fn(input_x):
        """Helper function."""
        return contiguous(input_x)
    return ops.grad(forward_fn, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_contiguous_contiguous_input(mode):
    """
    Feature: contiguous op with contiguous input.
    Description: test Tensor.contiguous with contiguous tensor input.
    Expectation: results and gradients match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    pt_x = torch.tensor(x)
    expect = generate_expect_forward_output(pt_x)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(pt_x, torch.tensor(grad))

    ms_x = ms.Tensor(x)
    output = contiguous_forward_func(ms_x)
    output_grad = contiguous_backward_func(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)
    assert output.asnumpy().flags.c_contiguous


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_contiguous_non_contiguous_input(mode):
    """
    Feature: contiguous op with non-contiguous input.
    Description: test Tensor.contiguous with non-contiguous tensor input.
    Expectation: results and gradients match PyTorch implementation and
    output is contiguous.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    expect = generate_expect_forward_output(pt_x)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(pt_x, torch.tensor(grad))

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    output = contiguous_forward_func(ms_x)
    output_grad = contiguous_backward_func(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_contiguous_empty_tensor(mode):
    """
    Feature: contiguous op with empty tensor.
    Description: test Tensor.contiguous with empty tensor input.
    Expectation: results match PyTorch implementation and output is contiguous.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, dtype)
        pt_x = torch.tensor(x)
        expect = generate_expect_forward_output(pt_x)

        ms_x = ms.Tensor(x)
        output = contiguous_forward_func(ms_x)

        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)
        assert output.asnumpy().flags.c_contiguous


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64,
                                   np.int32, np.int64])
def test_contiguous_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for contiguous operator.
    Description: test Tensor.contiguous with various dtypes.
    Expectation: results match PyTorch implementation and output is contiguous.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.int32: torch.int32,
        np.int64: torch.int64,
    }
    pt_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(pt_x)

    ms_x = ms.Tensor(x)
    output = contiguous_forward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert output.asnumpy().flags.c_contiguous

    if np.issubdtype(dtype, np.floating) and dtype != np.float16:
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            pt_x, torch.tensor(grad))
        output_grad = contiguous_backward_func(ms_x)
        allclose_nparray(expect_grad.detach().numpy(),
                         output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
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
def test_contiguous_dimensions(mode, shape):
    """
    Feature: dimension coverage for contiguous operator.
    Description: test Tensor.contiguous with 0D to 8D inputs.
    Expectation: results and gradients match PyTorch implementation and
    output is contiguous.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input(shape, dtype)
    pt_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(pt_x)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(pt_x, torch.tensor(grad))

    ms_x = ms.Tensor(x, dtype=ms.float32)
    output = contiguous_forward_func(ms_x)
    output_grad = contiguous_backward_func(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)
    assert output.asnumpy().flags.c_contiguous
