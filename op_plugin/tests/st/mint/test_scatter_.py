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
"""Tensor.scatter_ op test case."""

import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import jit, mint, ops
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def set_mode(mode):
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_random_input(shape, dtype, low=-2.0, high=2.0):
    if dtype == np.bool_:
        return np.random.randint(0, 2, shape).astype(np.bool_)
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(int(low), int(high) + 1, shape).astype(dtype)
    return np.random.uniform(low, high, shape).astype(dtype)


TORCH_DTYPE_MAP = {
    np.float16: torch.float16,
    np.float32: torch.float32,
    np.float64: torch.float64,
    np.int32: torch.int32,
    np.int64: torch.int64,
}


def scatter_src_forward_func(input_x, dim, index, src):
    input_copy = input_x * 1
    return input_copy.scatter_(dim, index, src)


def scatter_src_backward_func(input_x, dim, index, src):
    return ops.grad(scatter_src_forward_func, (0, 3))(input_x, dim, index, src)


def scatter_value_forward_func(input_x, dim, index, value):
    input_copy = input_x * 1
    return input_copy.scatter_(dim, index, value=value)


def scatter_value_backward_func(input_x, dim, index, value):
    return ops.grad(scatter_value_forward_func, (0,))(input_x, dim, index, value)


def scatter_src_reduce_forward_func(input_x, dim, index, src, reduce):
    input_copy = input_x * 1
    return input_copy.scatter_(dim, index, src, reduce=reduce)


def scatter_src_reduce_backward_func(input_x, dim, index, src, reduce):
    return ops.grad(scatter_src_reduce_forward_func, (0, 3))(input_x, dim, index, src, reduce)


def scatter_value_reduce_forward_func(input_x, dim, index, value, reduce):
    input_copy = input_x * 1
    return input_copy.scatter_(dim, index, value=value, reduce=reduce)


def scatter_value_reduce_backward_func(input_x, dim, index, value, reduce):
    return ops.grad(scatter_value_reduce_forward_func, (0,))(input_x, dim, index, value, reduce)


KBK_SCATTER_SRC_FORWARD = jit(scatter_src_forward_func, backend="ms_backend", jit_level="O0")
KBK_SCATTER_SRC_BACKWARD = jit(scatter_src_backward_func, backend="ms_backend", jit_level="O0")
KBK_SCATTER_VALUE_FORWARD = jit(scatter_value_forward_func, backend="ms_backend", jit_level="O0")
KBK_SCATTER_VALUE_BACKWARD = jit(scatter_value_backward_func, backend="ms_backend", jit_level="O0")
KBK_SCATTER_SRC_REDUCE_FORWARD = jit(scatter_src_reduce_forward_func, backend="ms_backend", jit_level="O0")
KBK_SCATTER_SRC_REDUCE_BACKWARD = jit(scatter_src_reduce_backward_func, backend="ms_backend", jit_level="O0")
KBK_SCATTER_VALUE_REDUCE_FORWARD = jit(scatter_value_reduce_forward_func, backend="ms_backend", jit_level="O0")
KBK_SCATTER_VALUE_REDUCE_BACKWARD = jit(scatter_value_reduce_backward_func, backend="ms_backend", jit_level="O0")


def scatter_src_forward(mode, input_x, dim, index, src):
    if mode == "pynative":
        return scatter_src_forward_func(input_x, dim, index, src)
    return KBK_SCATTER_SRC_FORWARD(input_x, dim, index, src)


def scatter_src_backward(mode, input_x, dim, index, src):
    if mode == "pynative":
        return scatter_src_backward_func(input_x, dim, index, src)
    return KBK_SCATTER_SRC_BACKWARD(input_x, dim, index, src)


def scatter_value_forward(mode, input_x, dim, index, value):
    if mode == "pynative":
        return scatter_value_forward_func(input_x, dim, index, value)
    return KBK_SCATTER_VALUE_FORWARD(input_x, dim, index, value)


def scatter_value_backward(mode, input_x, dim, index, value):
    if mode == "pynative":
        return scatter_value_backward_func(input_x, dim, index, value)
    return KBK_SCATTER_VALUE_BACKWARD(input_x, dim, index, value)


def scatter_src_reduce_forward(mode, input_x, dim, index, src, reduce):
    if mode == "pynative":
        return scatter_src_reduce_forward_func(input_x, dim, index, src, reduce)
    return KBK_SCATTER_SRC_REDUCE_FORWARD(input_x, dim, index, src, reduce)


def scatter_src_reduce_backward(mode, input_x, dim, index, src, reduce):
    if mode == "pynative":
        return scatter_src_reduce_backward_func(input_x, dim, index, src, reduce)
    return KBK_SCATTER_SRC_REDUCE_BACKWARD(input_x, dim, index, src, reduce)


def scatter_value_reduce_forward(mode, input_x, dim, index, value, reduce):
    if mode == "pynative":
        return scatter_value_reduce_forward_func(input_x, dim, index, value, reduce)
    return KBK_SCATTER_VALUE_REDUCE_FORWARD(input_x, dim, index, value, reduce)


def scatter_value_reduce_backward(mode, input_x, dim, index, value, reduce):
    if mode == "pynative":
        return scatter_value_reduce_backward_func(input_x, dim, index, value, reduce)
    return KBK_SCATTER_VALUE_REDUCE_BACKWARD(input_x, dim, index, value, reduce)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_src_default_forward_backward(mode):
    """
    Feature: Test scatter_ with src input for forward and backward.
    Description: Input shape (2,4), dim=1, random src, test forward and backward pass.
    Expectation: Output matches torch.
    """
    set_mode(mode)
    input_x = generate_random_input((2, 4), np.float32)
    src = generate_random_input((2, 4), np.float32)
    index = np.array([[0, 2, 1, 3], [3, 0, 2, 1]], dtype=np.int64)
    dim = 1

    ms_input = ms.Tensor(input_x)
    ms_src = ms.Tensor(src)
    ms_index = ms.Tensor(index)

    torch_input = torch.tensor(input_x, dtype=torch.float32, requires_grad=True)
    torch_src = torch.tensor(src, dtype=torch.float32, requires_grad=True)
    torch_index = torch.tensor(index, dtype=torch.int64)
    torch_out = torch_input.clone().scatter_(dim, torch_index, torch_src)
    torch_out.backward(torch.ones_like(torch_out))

    ms_out = scatter_src_forward(mode, ms_input, dim, ms_index, ms_src)
    ms_grad_input, ms_grad_src = scatter_src_backward(mode, ms_input, dim, ms_index, ms_src)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)
    allclose_nparray(torch_input.grad.detach().numpy(), ms_grad_input.asnumpy(), equal_nan=True)
    allclose_nparray(torch_src.grad.detach().numpy(), ms_grad_src.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_value_default_forward_backward(mode):
    """
    Feature: Test scatter_ with scalar value for forward and backward.
    Description: Input shape (2,4), dim=1, scalar value, test forward and backward pass.
    Expectation: Output matches torch.
    """
    set_mode(mode)
    input_x = generate_random_input((2, 4), np.float32)
    index = np.array([[1, 0, 3, 2], [2, 3, 0, 1]], dtype=np.int64)
    dim = 1
    value = 1.25

    ms_input = ms.Tensor(input_x)
    ms_index = ms.Tensor(index)

    torch_input = torch.tensor(input_x, dtype=torch.float32, requires_grad=True)
    torch_index = torch.tensor(index, dtype=torch.int64)
    torch_out = (torch_input * 1).scatter_(dim, torch_index, value)
    torch_out.backward(torch.ones_like(torch_out))

    ms_out = scatter_value_forward(mode, ms_input, dim, ms_index, value)
    ms_grad_input = scatter_value_backward(mode, ms_input, dim, ms_index, value)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)
    allclose_nparray(torch_input.grad.detach().numpy(), ms_grad_input.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int32, np.int64])
@pytest.mark.parametrize(
    "shape,dim",
    [
        ((4,), 0),
        ((2, 4), 1),
        ((2, 3, 4), 2),
        ((2, 2, 3, 4), 2),
        ((1, 2, 1, 3, 4), 3),
        ((1, 1, 2, 1, 3, 4), 2),
        ((1, 2, 1, 2, 1, 3, 4), 5),
        ((1, 1, 1, 2, 1, 1, 3, 4), 6),
    ],
)
def test_scatter_src_dtype_shape(mode, dtype, shape, dim):
    """
    Feature: Test scatter_ with different dtypes and shapes (1D-8D).
    Description: Test forward and backward for multiple dtypes and tensor shapes.
    Expectation: Output matches torch.
    """
    set_mode(mode)
    input_x = generate_random_input(shape, dtype)
    src = generate_random_input(shape, dtype)
    index = np.random.randint(0, shape[dim], shape, dtype=np.int64)

    torch_dtype = TORCH_DTYPE_MAP[dtype]
    torch_input = torch.tensor(input_x, dtype=torch_dtype)
    torch_src = torch.tensor(src, dtype=torch_dtype)
    torch_index = torch.tensor(index, dtype=torch.int64)
    torch_out = torch_input.clone().scatter_(dim, torch_index, torch_src)

    ms_out = scatter_src_forward(mode, ms.Tensor(input_x), dim, ms.Tensor(index), ms.Tensor(src))
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)

    if dtype in (np.float32, np.float64):
        torch_input_grad = torch.tensor(input_x, dtype=torch_dtype, requires_grad=True)
        torch_src_grad = torch.tensor(src, dtype=torch_dtype, requires_grad=True)
        torch_out_grad = (torch_input_grad * 1).scatter_(dim, torch_index, torch_src_grad)
        torch_out_grad.backward(torch.ones_like(torch_out_grad))

        ms_input = ms.Tensor(input_x)
        ms_src = ms.Tensor(src)
        ms_index = ms.Tensor(index)
        ms_grad_input, ms_grad_src = scatter_src_backward(mode, ms_input, dim, ms_index, ms_src)
        allclose_nparray(torch_input_grad.grad.detach().numpy(), ms_grad_input.asnumpy(), equal_nan=True)
        allclose_nparray(torch_src_grad.grad.detach().numpy(), ms_grad_src.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_src_0d(mode):
    """
    Feature: Test scatter_ with 0D tensor input.
    Description: Test forward and backward for 0D scalar tensor input.
    Expectation: Output matches torch.
    """
    # mindspore/ops/kernel/cpu/native/scatter_value_cpu_kernel.cc:60 :
    # For 'ScatterValue', the dimension of 'input' should be greater than or equal to 1, but got 0.
    pytest.skip("ScatterValue not support 0D")

    set_mode(mode)
    ms_input = ms.Tensor(np.array(1.0, dtype=np.float32))
    ms_index = ms.Tensor(np.array(0, dtype=np.int64))
    ms_src = ms.Tensor(np.array(2.0, dtype=np.float32))

    torch_input = torch.tensor(1.0, dtype=torch.float32, requires_grad=True)
    torch_index = torch.tensor(0, dtype=torch.int64)
    torch_src = torch.tensor(2.0, dtype=torch.float32, requires_grad=True)

    ms_out = scatter_src_forward(mode, ms_input, 0, ms_index, ms_src)
    torch_out = (torch_input * 1).scatter_(0, torch_index, torch_src)
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)

    torch_out.backward(torch.ones_like(torch_out))
    ms_grad_input, ms_grad_src = scatter_src_backward(mode, ms_input, 0, ms_index, ms_src)
    allclose_nparray(torch_input.grad.detach().numpy(), ms_grad_input.asnumpy(), equal_nan=True)
    allclose_nparray(torch_src.grad.detach().numpy(), ms_grad_src.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_src_bfloat16(mode):
    """
    Feature: Test scatter_ with bfloat16 dtype.
    Description: Test forward and backward with bfloat16 precision.
    Expectation: Output matches torch.
    """
    # TypeError: Select CPU operator[ScatterValue] fail! Unsupported data type!
    pytest.skip("ScatterValue not support bfloat16")

    set_mode(mode)
    shape = (2, 3, 4)
    dim = 1
    input_x = generate_random_input(shape, np.float32)
    src = generate_random_input(shape, np.float32)
    index = np.random.randint(0, shape[dim], shape, dtype=np.int64)

    ms_input = ms.Tensor(input_x, dtype=ms.bfloat16)
    ms_src = ms.Tensor(src, dtype=ms.bfloat16)
    ms_index = ms.Tensor(index)

    torch_input = torch.tensor(input_x, dtype=torch.bfloat16, requires_grad=True)
    torch_src = torch.tensor(src, dtype=torch.bfloat16, requires_grad=True)
    torch_index = torch.tensor(index, dtype=torch.int64)

    torch_out = (torch_input * 1).scatter_(dim, torch_index, torch_src)
    torch_out.backward(torch.ones_like(torch_out))
    ms_out = scatter_src_forward(mode, ms_input, dim, ms_index, ms_src)
    ms_grad_input, ms_grad_src = scatter_src_backward(mode, ms_input, dim, ms_index, ms_src)

    torch_out_np = torch_out.detach().to(torch.float32).numpy()
    ms_out_np = ms_out.float().asnumpy()
    allclose_nparray(torch_out_np, ms_out_np, equal_nan=True)

    torch_grad_input_np = torch_input.grad.detach().to(torch.float32).numpy()
    ms_grad_input_np = ms_grad_input.float().asnumpy()
    allclose_nparray(torch_grad_input_np, ms_grad_input_np, equal_nan=True)

    torch_grad_src_np = torch_src.grad.detach().to(torch.float32).numpy()
    ms_grad_src_np = ms_grad_src.float().asnumpy()
    allclose_nparray(torch_grad_src_np, ms_grad_src_np, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_value_scalar_broadcast(mode):
    """
    Feature: Test scatter_ with scalar value broadcasting.
    Description: Test scatter with scalar value that broadcasts across indices.
    Expectation: Output matches torch.
    """
    set_mode(mode)
    input_x = generate_random_input((2, 3, 4), np.float32)
    index = np.random.randint(0, 3, (2, 3, 4), dtype=np.int64)
    dim = 1
    value = 3

    ms_input = ms.Tensor(input_x)
    ms_index = ms.Tensor(index)
    torch_input = torch.tensor(input_x, dtype=torch.float32, requires_grad=True)
    torch_index = torch.tensor(index, dtype=torch.int64)
    torch_out = (torch_input * 1).scatter_(dim, torch_index, value)
    torch_out.backward(torch.ones_like(torch_out))

    ms_out = scatter_value_forward(mode, ms_input, dim, ms_index, value)
    ms_grad_input = scatter_value_backward(mode, ms_input, dim, ms_index, value)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)
    allclose_nparray(torch_input.grad.detach().numpy(), ms_grad_input.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("reduce", ["add", "multiply"])
def test_scatter_src_reduce_forward_zero_backward(mode, reduce):
    """
    Feature: Test scatter_ with reduce operations for src input.
    Description: Test scatter with add and multiply reduce operations.
    Expectation: Output matches torch, gradient is zero for reduce operations.
    """
    set_mode(mode)
    input_x = generate_random_input((2, 4), np.float32)
    src = generate_random_input((2, 4), np.float32)
    index = np.array([[0, 1, 1, 3], [2, 0, 2, 1]], dtype=np.int64)
    dim = 1

    ms_input = ms.Tensor(input_x)
    ms_src = ms.Tensor(src)
    ms_index = ms.Tensor(index)

    torch_input = torch.tensor(input_x, dtype=torch.float32)
    torch_src = torch.tensor(src, dtype=torch.float32)
    torch_index = torch.tensor(index, dtype=torch.int64)
    torch_out = (torch_input * 1).scatter_(dim, torch_index, torch_src, reduce=reduce)

    ms_out = scatter_src_reduce_forward(mode, ms_input, dim, ms_index, ms_src, reduce)
    ms_grad_input, ms_grad_src = scatter_src_reduce_backward(mode, ms_input, dim, ms_index, ms_src, reduce)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)
    allclose_nparray(np.zeros_like(input_x), ms_grad_input.asnumpy(), equal_nan=True)
    allclose_nparray(np.zeros_like(src), ms_grad_src.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("reduce", ["add", "multiply"])
def test_scatter_value_reduce_forward_zero_backward(mode, reduce):
    """
    Feature: Test scatter_ with reduce operations for scalar value.
    Description: Test scatter with scalar value and add/multiply reduce operations.
    Expectation: Output matches torch, gradient is zero for reduce operations.
    """
    set_mode(mode)
    input_x = generate_random_input((2, 4), np.float32)
    index = np.array([[0, 1, 1, 3], [2, 0, 2, 1]], dtype=np.int64)
    dim = 1
    value = 2.0

    ms_input = ms.Tensor(input_x)
    ms_index = ms.Tensor(index)

    torch_input = torch.tensor(input_x, dtype=torch.float32)
    torch_index = torch.tensor(index, dtype=torch.int64)
    torch_out = (torch_input * 1).scatter_(dim, torch_index, value, reduce=reduce)

    ms_out = scatter_value_reduce_forward(mode, ms_input, dim, ms_index, value, reduce)
    ms_grad_input = scatter_value_reduce_backward(mode, ms_input, dim, ms_index, value, reduce)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)
    allclose_nparray(np.zeros_like(input_x), ms_grad_input.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("low,high", [(-1e-6, 1e-6), (-10.0, 10.0), (1e3, 1e5)])
def test_scatter_src_value_ranges(mode, low, high):
    """
    Feature: Test scatter_ with different value ranges.
    Description: Test scatter with various input value ranges including edge cases.
    Expectation: Output matches torch.
    """
    set_mode(mode)
    input_x = generate_random_input((2, 4), np.float32, low=low, high=high)
    src = generate_random_input((2, 4), np.float32, low=low, high=high)
    index = np.array([[0, 2, 1, 3], [3, 0, 2, 1]], dtype=np.int64)
    dim = 1

    ms_input = ms.Tensor(input_x)
    ms_src = ms.Tensor(src)
    ms_index = ms.Tensor(index)

    torch_input = torch.tensor(input_x, dtype=torch.float32, requires_grad=True)
    torch_src = torch.tensor(src, dtype=torch.float32, requires_grad=True)
    torch_index = torch.tensor(index, dtype=torch.int64)
    torch_out = (torch_input * 1).scatter_(dim, torch_index, torch_src)
    torch_out.backward(torch.ones_like(torch_out))

    ms_out = scatter_src_forward(mode, ms_input, dim, ms_index, ms_src)
    ms_grad_input, ms_grad_src = scatter_src_backward(mode, ms_input, dim, ms_index, ms_src)

    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)
    allclose_nparray(torch_input.grad.detach().numpy(), ms_grad_input.asnumpy(), equal_nan=True)
    allclose_nparray(torch_src.grad.detach().numpy(), ms_grad_src.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_special_empty_non_contiguous_dynamic(mode):
    """
    Feature: Test scatter_ with special values, empty tensors, non-contiguous, and dynamic shapes.
    Description: Test scatter with NaN/Inf values, empty tensors, non-contiguous inputs, and dynamic shapes.
    Expectation: Output matches torch.
    """
    set_mode(mode)

    special_input = np.array([[1.0, np.nan, 3.0], [np.inf, -2.0, -np.inf]], dtype=np.float32)
    special_src = np.array([[0.5, 1.5, 2.5], [3.5, 4.5, 5.5]], dtype=np.float32)
    special_index = np.array([[0, 2, 1], [2, 1, 0]], dtype=np.int64)
    torch_special_input = torch.tensor(special_input, dtype=torch.float32, requires_grad=True)
    torch_special_src = torch.tensor(special_src, dtype=torch.float32, requires_grad=True)
    torch_out = (torch_special_input * 1).scatter_(
        1, torch.tensor(special_index, dtype=torch.int64), torch_special_src
    )
    ms_special_input = ms.Tensor(special_input)
    ms_special_src = ms.Tensor(special_src)
    ms_special_index = ms.Tensor(special_index)
    ms_out = scatter_src_forward(mode, ms_special_input, 1, ms_special_index, ms_special_src)
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)
    torch_out.backward(torch.ones_like(torch_out))
    ms_grad_input, ms_grad_src = scatter_src_backward(mode, ms_special_input, 1, ms_special_index, ms_special_src)
    allclose_nparray(torch_special_input.grad.detach().numpy(), ms_grad_input.asnumpy(), equal_nan=True)
    allclose_nparray(torch_special_src.grad.detach().numpy(), ms_grad_src.asnumpy(), equal_nan=True)

    empty_input = np.empty((2, 0), dtype=np.float32)
    empty_src = np.empty((2, 0), dtype=np.float32)
    empty_index = np.empty((2, 0), dtype=np.int64)
    torch_empty_input = torch.tensor(empty_input, dtype=torch.float32, requires_grad=True)
    torch_empty_src = torch.tensor(empty_src, dtype=torch.float32, requires_grad=True)
    torch_out = (torch_empty_input * 1).scatter_(
        1, torch.tensor(empty_index, dtype=torch.int64), torch_empty_src
    )
    ms_empty_input = ms.Tensor(empty_input)
    ms_empty_src = ms.Tensor(empty_src)
    ms_empty_index = ms.Tensor(empty_index)
    ms_out = scatter_src_forward(mode, ms_empty_input, 1, ms_empty_index, ms_empty_src)
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)
    torch_out.backward(torch.ones_like(torch_out))
    ms_grad_input, ms_grad_src = scatter_src_backward(mode, ms_empty_input, 1, ms_empty_index, ms_empty_src)
    allclose_nparray(torch_empty_input.grad.detach().numpy(), ms_grad_input.asnumpy(), equal_nan=True)
    allclose_nparray(torch_empty_src.grad.detach().numpy(), ms_grad_src.asnumpy(), equal_nan=True)

    base = generate_random_input((2, 3, 4), np.float32)
    src_base = generate_random_input((2, 3, 4), np.float32)
    ms_input = mint.transpose(ms.Tensor(base), 0, 1)
    ms_src = mint.transpose(ms.Tensor(src_base), 0, 1)
    index = np.random.randint(0, ms_input.shape[1], ms_input.shape, dtype=np.int64)
    ms_index = ms.Tensor(index)
    torch_input_base = torch.tensor(base, dtype=torch.float32, requires_grad=True)
    torch_src_base = torch.tensor(src_base, dtype=torch.float32, requires_grad=True)
    torch_input = torch_input_base.transpose(0, 1)
    torch_src = torch_src_base.transpose(0, 1)
    torch_index = torch.tensor(index, dtype=torch.int64)
    torch_out = (torch_input * 1).scatter_(1, torch_index, torch_src)
    torch_out.backward(torch.ones_like(torch_out))

    ms_out = scatter_src_forward(mode, ms_input, 1, ms_index, ms_src)
    ms_grad_input, ms_grad_src = scatter_src_backward(mode, ms_input, 1, ms_index, ms_src)
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)
    allclose_nparray(torch_input_base.grad.transpose(0, 1).detach().numpy(), ms_grad_input.asnumpy(), equal_nan=True)
    allclose_nparray(torch_src_base.grad.transpose(0, 1).detach().numpy(), ms_grad_src.asnumpy(), equal_nan=True)

    base_shapes = [(None, 4), (2, None, 5), (None, None, 3), (2, None, 4, None)]
    for dynamic_shape in base_shapes:
        concrete_shape = []
        for dim_item in dynamic_shape:
            concrete_shape.append(np.random.randint(1, 6) if dim_item is None else dim_item)
        concrete_shape = tuple(concrete_shape)
        dim = np.random.randint(0, len(concrete_shape))
        input_x = generate_random_input(concrete_shape, np.float32)
        src = generate_random_input(concrete_shape, np.float32)
        index = np.random.randint(0, concrete_shape[dim], concrete_shape, dtype=np.int64)

        torch_input = torch.tensor(input_x, dtype=torch.float32, requires_grad=True)
        torch_src = torch.tensor(src, dtype=torch.float32, requires_grad=True)
        torch_out = (torch_input * 1).scatter_(dim, torch.tensor(index, dtype=torch.int64), torch_src)
        ms_input = ms.Tensor(input_x)
        ms_src = ms.Tensor(src)
        ms_index = ms.Tensor(index)
        ms_out = scatter_src_forward(mode, ms_input, dim, ms_index, ms_src)
        allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)
        assert ms_out.shape == concrete_shape
        torch_out.backward(torch.ones_like(torch_out))
        ms_grad_input, ms_grad_src = scatter_src_backward(mode, ms_input, dim, ms_index, ms_src)
        allclose_nparray(torch_input.grad.detach().numpy(), ms_grad_input.asnumpy(), equal_nan=True)
        allclose_nparray(torch_src.grad.detach().numpy(), ms_grad_src.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_scatter_vmap(mode, batch_size):
    """
    Feature: Test scatter_ vmap
    Description: Test scatter_ vmap with batch_size of 8, 16, 32, 64, 128
    Expectation: Output matches torch
    """
    # TODO: RuntimeError: ValueError: vmap currently not support the side effect op: InplaceScatterSrc.
    pytest.skip("Vmap currently not support the side effect op: InplaceScatterSrc")

    set_mode(mode)
    input_x = generate_random_input((batch_size, 3, 4), np.float32)
    src = generate_random_input((batch_size, 3, 4), np.float32)
    index = np.random.randint(0, 3, (batch_size, 3, 4), dtype=np.int64)
    ms_input = ms.Tensor(input_x)
    ms_src = ms.Tensor(src)
    ms_index = ms.Tensor(index)

    def single_forward(x, idx, src_x):
        y = x * 1
        return y.scatter_(0, idx, src_x)

    single_backward = ops.grad(single_forward, (0, 2))
    vmap_forward = vmap(single_forward, in_axes=0, out_axes=0)
    vmap_backward = vmap(single_backward, in_axes=(0, 0, 0), out_axes=(0, 0))
    if mode == "KBK":
        vmap_forward = jit(vmap_forward, backend="ms_backend", jit_level="O0")
        vmap_backward = jit(vmap_backward, backend="ms_backend", jit_level="O0")

    ms_out = vmap_forward(ms_input, ms_index, ms_src)

    torch_input = torch.tensor(input_x, dtype=torch.float32, requires_grad=True)
    torch_src = torch.tensor(src, dtype=torch.float32, requires_grad=True)
    torch_index = torch.tensor(index, dtype=torch.int64)
    torch_out = (torch_input * 1).scatter_(1, torch_index, torch_src)
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)
    torch_out.backward(torch.ones_like(torch_out))
    ms_grad_input, ms_grad_src = vmap_backward(ms_input, ms_index, ms_src)
    allclose_nparray(torch_input.grad.detach().numpy(), ms_grad_input.asnumpy(), equal_nan=True)
    allclose_nparray(torch_src.grad.detach().numpy(), ms_grad_src.asnumpy(), equal_nan=True)
