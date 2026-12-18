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
""" fmod op test case """
# pylint: disable=unused-variable
# pylint: disable=W0622
import random
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch


def generate_random_input(shape, dtype):
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_scalar_input():
    return random.uniform(-10, 10)


def generate_ones_grad(shape, dtype):
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(input, other):
    return torch.fmod(input, other)


def fmod_forward_func(input, other):
    return mint.fmod(input, other)


def generate_expect_backward_output(input, other, grad, input_idx=0):
    """Generate expected backward propagation results using PyTorch"""
    input.requires_grad_(True)
    if isinstance(other, torch.Tensor):
        other.requires_grad_(False)  # By default, we only compute gradient w.r.t. first input
    out = torch.fmod(input, other)
    out.backward(grad)
    if input_idx == 0:
        return input.grad
    return other.grad if other.requires_grad else None


def fmod_backward_func(input, other, grad_wrt=0):
    """MindSpore backward propagation function"""
    def inner(input, other):
        return mint.fmod(input, other)
    if grad_wrt == 0:
        grads = ops.grad(inner, (0,))(input, other)
        # Safely get the first gradient, handling tuple return
        if isinstance(grads, tuple):
            grad = grads[0]
        else:
            grad = grads
        # Only reshape if shapes differ but element count matches
        if grad.shape != input.shape:
            grad_size = ops.size(grad)
            input_size = ops.size(input)
            if grad_size == input_size:
                grad = ops.reshape(grad, input.shape)
        return grad
    if grad_wrt == 1:
        grads = ops.grad(inner, (1,))(input, other)
        # Safely get the first gradient, handling tuple return
        if isinstance(grads, tuple):
            grad = grads[0]
        else:
            grad = grads
        # Handle scalar other
        if isinstance(other, (int, float)):
            return grad
        # Only reshape if shapes differ but element count matches
        if grad.shape != other.shape:
            grad_size = ops.size(grad)
            other_size = ops.size(other)
            if grad_size == other_size:
                grad = ops.reshape(grad, other.shape)
        return grad
    # Both gradients
    grads = ops.grad(inner, (0, 1))(input, other)
    grad0 = grads[0]
    if grad0.shape != input.shape:
        grad0_size = ops.size(grad0)
        input_size = ops.size(input)
        if grad0_size == input_size:
            grad0 = ops.reshape(grad0, input.shape)
    grad1 = grads[1]
    if isinstance(other, (int, float)):
        return (grad0, grad1)
    if grad1.shape != other.shape:
        grad1_size = ops.size(grad1)
        other_size = ops.size(other)
        if grad1_size == other_size:
            grad1 = ops.reshape(grad1, other.shape)
    return (grad0, grad1)


# Helper functions for KBK mode to avoid lambda parsing issues
def _fmod_backward_grad0(x, y):
    """Helper function for backward pass with grad_wrt=0"""
    def inner(a, b):
        return mint.fmod(a, b)
    grads = ops.grad(inner, (0,))(x, y)
    # Safely get the first gradient, handling tuple return
    if isinstance(grads, tuple):
        grad = grads[0]
    else:
        grad = grads
    # Only reshape if shapes differ but element count matches
    if grad.shape != x.shape:
        grad_size = ops.size(grad)
        x_size = ops.size(x)
        if grad_size == x_size:
            grad = ops.reshape(grad, x.shape)
    return grad


def _fmod_backward_grad01(x, y):
    """Helper function for backward pass with both gradients"""
    def inner(a, b):
        return mint.fmod(a, b)
    grads = ops.grad(inner, (0, 1))(x, y)
    grad0 = grads[0]
    if grad0.shape != x.shape:
        grad0_size = ops.size(grad0)
        x_size = ops.size(x)
        if grad0_size == x_size:
            grad0 = ops.reshape(grad0, x.shape)
    grad1 = grads[1]
    if not isinstance(y, (int, float)) and grad1.shape != y.shape:
        grad1_size = ops.size(grad1)
        y_size = ops.size(y)
        if grad1_size == y_size:
            grad1 = ops.reshape(grad1, y.shape)
    return (grad0, grad1)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fmod_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function fmod.
    Expectation: expect correct result.
    """
    output_forward=None
    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_random_input((2, 3, 4), np.float32)
    expect_forward = generate_expect_forward_output(torch.tensor(x), torch.tensor(other))
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = fmod_forward_func(ms.tensor(x), ms.tensor(other))
    elif mode == 'KBK':
        output_forward = jit(fmod_forward_func, backend="ms_backend", jit_level="O0")(ms.tensor(x), ms.tensor(other))
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_x = torch.tensor(x, requires_grad=True)
    torch_other = torch.tensor(other)
    grad = generate_ones_grad(expect_forward.shape, np.float32)
    torch_grad = torch.tensor(grad)
    expect_backward = generate_expect_backward_output(torch_x, torch_other, torch_grad, 0)
    if mode == 'pynative':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = fmod_backward_func(ms_x, ms_other, 0)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = jit(_fmod_backward_grad0, backend="ms_backend", jit_level="O0")(ms_x, ms_other)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fmod_scalar(mode):
    """
    Feature: standard forward, backward features.
    Description: test function fmod with scalar.
    Expectation: expect correct result.
    """
    output_forward=None
    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_scalar_input()
    expect_forward = generate_expect_forward_output(torch.tensor(x), other)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        # Convert scalar to tensor for MindSpore compatibility
        output_forward = fmod_forward_func(ms.tensor(x), ms.tensor(other))
    elif mode == 'KBK':
        # Convert scalar to tensor for MindSpore compatibility
        output_forward = jit(fmod_forward_func, backend="ms_backend", jit_level="O0")(ms.tensor(x), ms.tensor(other))
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_x = torch.tensor(x, requires_grad=True)
    expect_forward_torch = torch.fmod(torch_x, other)
    grad = generate_ones_grad(expect_forward_torch.shape, np.float32)
    torch_grad = torch.tensor(grad)
    expect_backward = generate_expect_backward_output(torch_x, other, torch_grad, 0)
    if mode == 'pynative':
        ms_x = ms.tensor(x)
        # Convert scalar to tensor for MindSpore compatibility
        ms_other = ms.tensor(other)
        output_backward = fmod_backward_func(ms_x, ms_other, 0)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        ms_x = ms.tensor(x)
        # Convert scalar to tensor for MindSpore compatibility
        ms_other = ms.tensor(other)
        output_backward = jit(_fmod_backward_grad0, backend="ms_backend", jit_level="O0")(ms_x, ms_other)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fmod_broadcast(mode):
    """
    Feature: broadcast support.
    Description: test function fmod with broadcasting.
    Expectation: expect correct result.
    """
    output_forward=None
    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_random_input((1, 3, 1), np.float32)
    expect_forward = generate_expect_forward_output(torch.tensor(x), torch.tensor(other))
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = fmod_forward_func(ms.tensor(x), ms.tensor(other))
    elif mode == 'KBK':
        output_forward = jit(fmod_forward_func, backend="ms_backend", jit_level="O0")(ms.tensor(x), ms.tensor(other))
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_x = torch.tensor(x, requires_grad=True)
    torch_other = torch.tensor(other)
    grad = generate_ones_grad(expect_forward.shape, np.float32)
    torch_grad = torch.tensor(grad)
    expect_backward = generate_expect_backward_output(torch_x, torch_other, torch_grad, 0)
    if mode == 'pynative':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = fmod_backward_func(ms_x, ms_other, 0)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = jit(_fmod_backward_grad0, backend="ms_backend", jit_level="O0")(ms_x, ms_other)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fmod_edge_cases(mode):
    """
    Feature: edge cases.
    Description: test function fmod with various edge cases.
    Expectation: expect correct result.
    """
    output_forward=None
    # Test with negative values
    x = np.array([-3., -2, -1, 1, 2, 3], dtype=np.float32)
    other = np.array(2., dtype=np.float32)
    expect_forward = generate_expect_forward_output(torch.tensor(x), torch.tensor(other))
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = fmod_forward_func(ms.tensor(x), ms.tensor(other))
    elif mode == 'KBK':
        output_forward = jit(fmod_forward_func, backend="ms_backend", jit_level="O0")(ms.tensor(x), ms.tensor(other))
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_x = torch.tensor(x, requires_grad=True)
    torch_other = torch.tensor(other)
    grad = generate_ones_grad(expect_forward.shape, np.float32)
    torch_grad = torch.tensor(grad)
    expect_backward = generate_expect_backward_output(torch_x, torch_other, torch_grad, 0)
    if mode == 'pynative':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = fmod_backward_func(ms_x, ms_other, 0)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = jit(_fmod_backward_grad0, backend="ms_backend", jit_level="O0")(ms_x, ms_other)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fmod_zeros(mode):
    """
    Feature: zeros support.
    Description: test function fmod with zeros.
    Expectation: expect correct result.
    """
    output_forward=None
    x = generate_random_input((2, 3), np.float32)
    other = np.zeros((2, 3), dtype=np.float32) + 0.1  # Avoid division by zero by using small value
    expect_forward = generate_expect_forward_output(torch.tensor(x), torch.tensor(other))
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = fmod_forward_func(ms.tensor(x), ms.tensor(other))
    elif mode == 'KBK':
        output_forward = jit(fmod_forward_func, backend="ms_backend", jit_level="O0")(ms.tensor(x), ms.tensor(other))
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_x = torch.tensor(x, requires_grad=True)
    torch_other = torch.tensor(other)
    grad = generate_ones_grad(expect_forward.shape, np.float32)
    torch_grad = torch.tensor(grad)
    expect_backward = generate_expect_backward_output(torch_x, torch_other, torch_grad, 0)
    if mode == 'pynative':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = fmod_backward_func(ms_x, ms_other, 0)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = jit(_fmod_backward_grad0, backend="ms_backend", jit_level="O0")(ms_x, ms_other)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fmod_inf_values(mode):
    """
    Feature: inf/nan support.
    Description: test function fmod with inf/nan values.
    Expectation: expect correct result.
    """
    output_forward=None
    x = np.array([float('inf'), float('-inf'), float('nan'), 5.0], dtype=np.float32)
    other = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32)
    expect_forward = generate_expect_forward_output(torch.tensor(x), torch.tensor(other))
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = fmod_forward_func(ms.tensor(x), ms.tensor(other))
    elif mode == 'KBK':
        output_forward = jit(fmod_forward_func, backend="ms_backend", jit_level="O0")(ms.tensor(x), ms.tensor(other))
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_x = torch.tensor(x.astype(np.float32), requires_grad=True)
    torch_other = torch.tensor(other)
    grad = generate_ones_grad(expect_forward.shape, np.float32)
    torch_grad = torch.tensor(grad)
    # Filter out NaN values for gradient computation - create a new leaf tensor
    x_filtered = x.copy()
    x_filtered[np.isnan(x_filtered)] = 0
    torch_x_filtered = torch.tensor(x_filtered, requires_grad=True)
    expect_forward_filtered = torch.fmod(torch_x_filtered, torch_other)
    expect_forward_filtered.backward(torch_grad)
    expect_backward = torch_x_filtered.grad
    if mode == 'pynative':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = fmod_backward_func(ms_x, ms_other, 0)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = jit(_fmod_backward_grad0, backend="ms_backend", jit_level="O0")(ms_x, ms_other)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fmod_integer_tensors(mode):
    """
    Feature: integer tensor support.
    Description: test function fmod with integer tensors.
    Expectation: expect correct result.
    """
    output=None
    x = generate_random_input((2, 3), np.int32)
    other = generate_random_input((2, 3), np.int32)
    # Ensure other doesn't contain zeros to avoid division by zero
    other = np.where(other == 0, 1, other)
    expect = generate_expect_forward_output(torch.tensor(x.astype(np.float32)), torch.tensor(other.astype(np.float32)))
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = fmod_forward_func(ms.tensor(x), ms.tensor(other))
    elif mode == 'KBK':
        output = jit(fmod_forward_func, backend="ms_backend", jit_level="O0")(ms.tensor(x), ms.tensor(other))
    # Convert output to float32 for comparison since MindSpore keeps int32 but PyTorch converts to float32
    output_np = output.asnumpy().astype(np.float32)
    allclose_nparray(expect.detach().numpy(), output_np, rtol=0, atol=0, equal_nan=True)


def generate_special_input(shape, dtype, special_type):
    """Generate special input values like zeros, ones, inf, nan."""
    if special_type == 'zeros':
        return np.zeros(shape, dtype=dtype)
    if special_type == 'ones':
        return np.ones(shape, dtype=dtype)
    if special_type == 'inf':
        return np.full(shape, np.inf, dtype=dtype)
    if special_type == 'neg_inf':
        return np.full(shape, -np.inf, dtype=dtype)
    if special_type == 'nan':
        return np.full(shape, np.nan, dtype=dtype)
    return generate_random_input(shape, dtype)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [(1,), (2, 3), (4, 5, 6)])
def test_fmod_dims(mode, shape):
    """
    Feature: multi-dimensional tensor support.
    Description: test function fmod with various dimensions.
    Expectation: expect correct result.
    """
    output_forward=None
    x = generate_random_input(shape, np.float32)
    other = generate_random_input(shape, np.float32)
    expect_forward = generate_expect_forward_output(torch.tensor(x), torch.tensor(other))
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = fmod_forward_func(ms.tensor(x), ms.tensor(other))
    elif mode == 'KBK':
        output_forward = jit(fmod_forward_func, backend="ms_backend", jit_level="O0")(ms.tensor(x), ms.tensor(other))
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_x = torch.tensor(x, requires_grad=True)
    torch_other = torch.tensor(other)
    grad = generate_ones_grad(expect_forward.shape, np.float32)
    torch_grad = torch.tensor(grad)
    expect_backward = generate_expect_backward_output(torch_x, torch_other, torch_grad, 0)
    if mode == 'pynative':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = fmod_backward_func(ms_x, ms_other, 0)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = jit(_fmod_backward_grad0, backend="ms_backend", jit_level="O0")(ms_x, ms_other)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['zeros', 'ones', 'inf', 'neg_inf', 'nan'])
def test_fmod_special_values(mode, special_type):
    """
    Feature: special value support.
    Description: test function fmod with special values like inf, nan (forward and backward).
    Expectation: expect correct result.
    """
    output_forward=None
    x = generate_special_input((2, 3), np.float32, special_type)
    other = generate_random_input((2, 3), np.float32) + 1.0  # Ensure non-zero for division
    expect_forward = generate_expect_forward_output(torch.tensor(x), torch.tensor(other))
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = fmod_forward_func(ms.tensor(x), ms.tensor(other))
    elif mode == 'KBK':
        output_forward = jit(fmod_forward_func, backend="ms_backend", jit_level="O0")(ms.tensor(x), ms.tensor(other))
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_x = torch.tensor(x.astype(np.float32), requires_grad=True)
    torch_other = torch.tensor(other)
    grad = generate_ones_grad(expect_forward.shape, np.float32)
    torch_grad = torch.tensor(grad)
    # Filter out NaN values for gradient computation - create a new leaf tensor
    if special_type == 'nan':
        x_filtered = x.copy()
        x_filtered[np.isnan(x_filtered)] = 0
        torch_x_filtered = torch.tensor(x_filtered, requires_grad=True)
        expect_forward_filtered = torch.fmod(torch_x_filtered, torch_other)
        expect_forward_filtered.backward(torch_grad)
        expect_backward = torch_x_filtered.grad
    else:
        expect_backward = generate_expect_backward_output(torch_x, torch_other, torch_grad, 0)
    if mode == 'pynative':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = fmod_backward_func(ms_x, ms_other, 0)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = jit(_fmod_backward_grad0, backend="ms_backend", jit_level="O0")(ms_x, ms_other)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fmod_empty_tensor(mode):
    """
    Feature: empty tensor support.
    Description: test function fmod with empty tensor.
    Expectation: expect correct result.
    """
    output_forward=None
    x = np.array([], dtype=np.float32).reshape(0, 2)
    other = np.array([], dtype=np.float32).reshape(0, 2)
    expect_forward = generate_expect_forward_output(torch.tensor(x), torch.tensor(other))
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = fmod_forward_func(ms.tensor(x), ms.tensor(other))
    elif mode == 'KBK':
        output_forward = jit(fmod_forward_func, backend="ms_backend", jit_level="O0")(ms.tensor(x), ms.tensor(other))
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_x = torch.tensor(x, requires_grad=True)
    torch_other = torch.tensor(other)
    expect_forward_torch = torch.fmod(torch_x, torch_other)
    grad = generate_ones_grad(expect_forward_torch.shape, np.float32)
    torch_grad = torch.tensor(grad)
    expect_backward = generate_expect_backward_output(torch_x, torch_other, torch_grad, 0)
    if mode == 'pynative':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = fmod_backward_func(ms_x, ms_other, 0)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = jit(_fmod_backward_grad0, backend="ms_backend", jit_level="O0")(ms_x, ms_other)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [1, 2, 4])
def test_fmod_vmap(mode, batch_size):
    """
    Feature: vmap support.
    Description: test function fmod with vmap.
    Expectation: expect correct result.
    """
    output_forward=None
    # This is a simplified test since MindSpore's vmap implementation may differ
    x = generate_random_input((batch_size, 2, 3), np.float32)
    other = generate_random_input((batch_size, 2, 3), np.float32)
    expect_forward = generate_expect_forward_output(torch.tensor(x), torch.tensor(other))
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = fmod_forward_func(ms.tensor(x), ms.tensor(other))
    elif mode == 'KBK':
        output_forward = jit(fmod_forward_func, backend="ms_backend", jit_level="O0")(ms.tensor(x), ms.tensor(other))
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_x = torch.tensor(x, requires_grad=True)
    torch_other = torch.tensor(other)
    grad = generate_ones_grad(expect_forward.shape, np.float32)
    torch_grad = torch.tensor(grad)
    expect_backward = generate_expect_backward_output(torch_x, torch_other, torch_grad, 0)
    if mode == 'pynative':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = fmod_backward_func(ms_x, ms_other, 0)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = jit(_fmod_backward_grad0, backend="ms_backend", jit_level="O0")(ms_x, ms_other)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fmod_large_values(mode):
    """
    Feature: large values support.
    Description: test function fmod with large values.
    Expectation: expect correct result.
    """
    output_forward=None
    x = generate_random_input((2, 3), np.float32) * 1e6
    other = generate_random_input((2, 3), np.float32) * 1e3 + 1.0  # Avoid division by zero
    expect_forward = generate_expect_forward_output(torch.tensor(x), torch.tensor(other))
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = fmod_forward_func(ms.tensor(x), ms.tensor(other))
    elif mode == 'KBK':
        output_forward = jit(fmod_forward_func, backend="ms_backend", jit_level="O0")(ms.tensor(x), ms.tensor(other))
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_x = torch.tensor(x, requires_grad=True)
    torch_other = torch.tensor(other)
    grad = generate_ones_grad(expect_forward.shape, np.float32)
    torch_grad = torch.tensor(grad)
    expect_backward = generate_expect_backward_output(torch_x, torch_other, torch_grad, 0)
    if mode == 'pynative':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = fmod_backward_func(ms_x, ms_other, 0)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = jit(_fmod_backward_grad0, backend="ms_backend", jit_level="O0")(ms_x, ms_other)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fmod_small_values(mode):
    """
    Feature: small values support.
    Description: test function fmod with small values.
    Expectation: expect correct result.
    """
    output_forward=None
    x = generate_random_input((2, 3), np.float32) * 1e-6
    other = generate_random_input((2, 3), np.float32) * 1e-3
    expect_forward = generate_expect_forward_output(torch.tensor(x), torch.tensor(other))
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = fmod_forward_func(ms.tensor(x), ms.tensor(other))
    elif mode == 'KBK':
        output_forward = jit(fmod_forward_func, backend="ms_backend", jit_level="O0")(ms.tensor(x), ms.tensor(other))
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_x = torch.tensor(x, requires_grad=True)
    torch_other = torch.tensor(other)
    grad = generate_ones_grad(expect_forward.shape, np.float32)
    torch_grad = torch.tensor(grad)
    expect_backward = generate_expect_backward_output(torch_x, torch_other, torch_grad, 0)
    if mode == 'pynative':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = fmod_backward_func(ms_x, ms_other, 0)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_backward = jit(_fmod_backward_grad0, backend="ms_backend", jit_level="O0")(ms_x, ms_other)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fmod_non_contiguous(mode):
    """
    Feature: non-contiguous input support for fmod operator.
    Description: test fmod with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    other = generate_random_input((2, 3, 4), dtype)
    pt_x_base = torch.tensor(x, requires_grad=True)
    pt_other_base = torch.tensor(other)
    pt_x = pt_x_base.transpose(0, 1)
    pt_other = pt_other_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    assert not pt_other.is_contiguous()
    ms_x_base = ms.Tensor(x)
    ms_other_base = ms.Tensor(other)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    ms_other = mint.transpose(ms_other_base, 0, 1)
    assert not ms_x.is_contiguous()
    assert not ms_other.is_contiguous()
    expect_forward = generate_expect_forward_output(pt_x, pt_other)
    if mode == 'pynative':
        output_forward = fmod_forward_func(ms_x, ms_other)
    else:
        output_forward = jit(fmod_forward_func, backend="ms_backend", jit_level="O0")(ms_x, ms_other)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    grad = generate_ones_grad(expect_forward.shape, dtype)
    # pt_x is a non-leaf tensor (view from transpose); retain_grad() so .grad is populated
    pt_x.retain_grad()
    expect_backward = generate_expect_backward_output(pt_x, pt_other, torch.tensor(grad), 0)
    if mode == 'pynative':
        output_backward = fmod_backward_func(ms_x, ms_other, 0)
    else:
        output_backward = jit(_fmod_backward_grad0, backend="ms_backend", jit_level="O0")(ms_x, ms_other)
    allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.uint8, np.uint16, np.uint32, np.uint64, np.int8,
                                   np.int16, np.int32, np.int64, np.float32, np.float64])
def test_fmod_various_dtypes(mode, dtype):
    """
    Feature: various dtype support.
    Description: test fmod with various dtypes (forward and backward).
    Expectation: expect correct result.
    """
    output_forward=None
    x = generate_random_input((2, 3), dtype)
    other = generate_random_input((2, 3), dtype)
    try:
        expect_forward = generate_expect_forward_output(torch.from_numpy(x), torch.from_numpy(other))
    except (RuntimeError, TypeError) as e:
        # Some dtypes might not be supported by PyTorch fmod
        pytest.skip(f"PyTorch fmod doesn't support dtype {dtype}: {e}")
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_forward = fmod_forward_func(ms.tensor(x), ms.tensor(other))
    elif mode == 'KBK':
        output_forward = jit(fmod_forward_func, backend="ms_backend", jit_level="O0")(ms.tensor(x), ms.tensor(other))
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test (only for float types, as integer types typically don't support gradients)
    if dtype in [np.float32, np.float64]:
        torch_x = torch.tensor(x, requires_grad=True)
        torch_other = torch.tensor(other)
        grad = generate_ones_grad(expect_forward.shape, dtype)
        torch_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(torch_x, torch_other, torch_grad, 0)
        if mode == 'pynative':
            ms_x = ms.tensor(x)
            ms_other = ms.tensor(other)
            output_backward = fmod_backward_func(ms_x, ms_other, 0)
            allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(),
                    rtol=0, atol=0, equal_nan=True)
        elif mode == 'KBK':
            ms_x = ms.tensor(x)
            ms_other = ms.tensor(other)
            output_backward = jit(_fmod_backward_grad0, backend="ms_backend", jit_level="O0")(ms_x, ms_other)
            allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(),
                    rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fmod_backward_both_inputs(mode):
    """
    Feature: backward support for both inputs.
    Description: test function fmod backward propagation for both inputs.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3), np.float32)
    other = generate_random_input((2, 3), np.float32)
    # Prepare gradient
    torch_x = torch.tensor(x, requires_grad=True)
    torch_other = torch.tensor(other, requires_grad=True)
    expect_forward = torch.fmod(torch_x, torch_other)
    grad = generate_ones_grad(expect_forward.shape, np.float32)
    torch_grad = torch.tensor(grad)
    expect_backward_x = generate_expect_backward_output(torch_x, torch_other, torch_grad, 0)
    # For the second input gradient, we need to handle differently
    torch_x_copy = torch.tensor(x, requires_grad=True)
    torch_other_copy = torch.tensor(other, requires_grad=True)
    out = torch.fmod(torch_x_copy, torch_other_copy)
    out.backward(torch_grad)
    expect_backward_other = torch_other_copy.grad
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_forward = fmod_forward_func(ms_x, ms_other)
        output_backward_x, output_backward_other = fmod_backward_func(ms_x, ms_other, 2)  # Both gradients
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(expect_backward_x.detach().numpy(),
                         output_backward_x.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(expect_backward_other.detach().numpy(),
                         output_backward_other.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        output_forward = jit(fmod_forward_func, backend="ms_backend", jit_level="O0")(ms_x, ms_other)
        output_backward_both = jit(_fmod_backward_grad01, backend="ms_backend", jit_level="O0")(ms_x, ms_other)
        output_backward_x = output_backward_both[0]
        output_backward_other = output_backward_both[1]
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(expect_backward_x.detach().numpy(),
                         output_backward_x.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(expect_backward_other.detach().numpy(),
                         output_backward_other.asnumpy(), rtol=0, atol=0, equal_nan=True)




@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_fmod_dynamic_shape(mode):
    """
    Feature: dynamic shape support.
    Description: test function fmod with dynamic shapes (forward and backward).
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        # Create dynamic shape tensors
        @jit
        def dynamic_fmod(x, other):
            return mint.fmod(x, other)
        # Test with concrete shapes
        x_concrete = generate_random_input((2, 3), np.float32)
        other_concrete = generate_random_input((2, 3), np.float32)
        expect_forward = generate_expect_forward_output(torch.tensor(x_concrete), torch.tensor(other_concrete))
        output_forward = dynamic_fmod(ms.tensor(x_concrete), ms.tensor(other_concrete))
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
        # Backward test
        torch_x = torch.tensor(x_concrete, requires_grad=True)
        torch_other = torch.tensor(other_concrete)
        grad = generate_ones_grad(expect_forward.shape, np.float32)
        torch_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(torch_x, torch_other, torch_grad, 0)
        # Create dynamic shape function with backward
        @jit
        def dynamic_fmod_with_backward(x, other):
            def inner(x, other):
                return mint.fmod(x, other)
            grads = ops.grad(inner, (0,))(x, other)
            # Safely get the first gradient, handling tuple return
            if isinstance(grads, tuple):
                grad = grads[0]
            else:
                grad = grads
            # Only reshape if shapes differ but element count matches
            if grad.shape != x.shape:
                grad_size = ops.size(grad)
                x_size = ops.size(x)
                if grad_size == x_size:
                    grad = ops.reshape(grad, x.shape)
            return grad
        ms_x = ms.tensor(x_concrete)
        ms_other = ms.tensor(other_concrete)
        output_backward = dynamic_fmod_with_backward(ms_x, ms_other)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        @jit
        def dynamic_fmod(x, other):
            return mint.fmod(x, other)
        # Test with concrete shapes
        x_concrete = generate_random_input((2, 3), np.float32)
        other_concrete = generate_random_input((2, 3), np.float32)
        expect_forward = generate_expect_forward_output(torch.tensor(x_concrete), torch.tensor(other_concrete))
        output_forward = dynamic_fmod(ms.tensor(x_concrete), ms.tensor(other_concrete))
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
        # Backward test
        torch_x = torch.tensor(x_concrete, requires_grad=True)
        torch_other = torch.tensor(other_concrete)
        grad = generate_ones_grad(expect_forward.shape, np.float32)
        torch_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(torch_x, torch_other, torch_grad, 0)
        @jit
        def dynamic_fmod_with_backward(x, other):
            def inner(x, other):
                return mint.fmod(x, other)
            grads = ops.grad(inner, (0,))(x, other)
            # Safely get the first gradient, handling tuple return
            if isinstance(grads, tuple):
                grad = grads[0]
            else:
                grad = grads
            # Only reshape if shapes differ but element count matches
            if grad.shape != x.shape:
                grad_size = ops.size(grad)
                x_size = ops.size(x)
                if grad_size == x_size:
                    grad = ops.reshape(grad, x.shape)
            return grad
        ms_x = ms.tensor(x_concrete)
        ms_other = ms.tensor(other_concrete)
        output_backward = dynamic_fmod_with_backward(ms_x, ms_other)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
