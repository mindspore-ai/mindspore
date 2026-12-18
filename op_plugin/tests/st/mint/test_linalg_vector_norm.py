#!/usr/bin/env python3
# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
""" linalg.vector_norm op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, jit, ops
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward
import torch


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_expect_forward_output(x, ord_val=2, dim=None, keepdim=False, dtype=None):
    """Generate expected output using PyTorch linalg.vector_norm."""
    return torch.linalg.vector_norm(x, ord=ord_val, dim=dim, keepdim=keepdim, dtype=dtype)


def linalg_vector_norm_forward_func(x, ord_val=2, dim=None, keepdim=False, dtype=None):
    """Forward function for mint.linalg.vector_norm."""
    return mint.linalg.vector_norm(x, ord=ord_val, dim=dim, keepdim=keepdim, dtype=dtype)


def linalg_vector_norm_backward_func(x, ord_val=2, dim=None, keepdim=False):
    """MindSpore backward (grad) function wrapper."""
    def forward_fn(x):
        return mint.linalg.vector_norm(x, ord=ord_val, dim=dim, keepdim=keepdim)
    return ops.grad(forward_fn, (0,))(x)


def generate_expect_backward_output(x, grad, ord_val=2, dim=None, keepdim=False):
    """Generate expected backward output using PyTorch."""
    x.requires_grad = True
    out = torch.linalg.vector_norm(x, ord=ord_val, dim=dim, keepdim=keepdim)
    out.backward(grad)
    return x.grad


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_linalg_vector_norm_std(mode):
    """
    Feature: Standard forward and backward features
    Description: Test standard forward and backward functionality of linalg.vector_norm
    Expectation: Expect correct result consistent with PyTorch
    """
    np.random.seed(0)
    dtype = np.float32
    x = generate_random_input((3, 4, 5), dtype)

    pt_x = torch.tensor(x, dtype=torch.float32)
    expect = torch.linalg.vector_norm(pt_x)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linalg_vector_norm_forward_func(ms.Tensor(x))
    else:
        output = jit(linalg_vector_norm_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x)
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        pt_x.requires_grad = True
        pt_out = torch.linalg.vector_norm(pt_x)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad = pt_x.grad

        if mode == "pynative":
            ms_grad = linalg_vector_norm_backward_func(ms.Tensor(x))
        else:
            ms_grad = jit(linalg_vector_norm_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x)
            )

        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_linalg_vector_norm_dtype_coverage(mode, dtype):
    """
    Feature: Data type coverage test
    Description: Test linalg.vector_norm with various data types
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(1)
    x = generate_random_input((3, 4, 5), dtype)

    torch_dtype_map = {np.float32: torch.float32, np.float64: torch.float64}
    pt_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = torch.linalg.vector_norm(pt_x)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linalg_vector_norm_forward_func(ms.Tensor(x))
    else:
        output = jit(linalg_vector_norm_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x)
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        pt_x.requires_grad = True
        pt_out = torch.linalg.vector_norm(pt_x)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad = pt_x.grad

        if mode == "pynative":
            ms_grad = linalg_vector_norm_backward_func(ms.Tensor(x))
        else:
            ms_grad = jit(linalg_vector_norm_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x)
            )

        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("ord_val", [0.0, 1.0, 2.0, 3.5, -1.0, -2.5, float("inf"), -float("inf")])
def test_linalg_vector_norm_ord_values(mode, ord_val):
    """
    Feature: ord parameter coverage test
    Description: Test linalg.vector_norm with different ord values
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(2)
    dtype = np.float32
    x = generate_random_input((3, 4, 5), dtype)

    pt_x = torch.tensor(x, dtype=torch.float32)
    expect = torch.linalg.vector_norm(pt_x, ord=ord_val)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linalg_vector_norm_forward_func(ms.Tensor(x), ord_val=ord_val)
    else:
        output = jit(linalg_vector_norm_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x), ord_val=ord_val
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype) and ord_val >= 1.0 and ord_val != float("inf"):
        pt_x.requires_grad = True
        pt_out = torch.linalg.vector_norm(pt_x, ord=ord_val)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad = pt_x.grad

        if mode == "pynative":
            ms_grad = linalg_vector_norm_backward_func(ms.Tensor(x), ord_val=ord_val)
        else:
            ms_grad = jit(linalg_vector_norm_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x), ord_val
            )

        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dim", [None, 0, 1, 2, -1, (0, 1), (1, 2), (0, 2)])
@pytest.mark.parametrize("keepdim", [True, False])
def test_linalg_vector_norm_dim_keepdim(mode, dim, keepdim):
    """
    Feature: dim and keepdim parameter coverage test
    Description: Test linalg.vector_norm with different dim and keepdim values
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(3)
    dtype = np.float32
    x = generate_random_input((3, 4, 5), dtype)

    pt_x = torch.tensor(x, dtype=torch.float32)
    expect = torch.linalg.vector_norm(pt_x, dim=dim, keepdim=keepdim)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linalg_vector_norm_forward_func(ms.Tensor(x), dim=dim, keepdim=keepdim)
    else:
        output = jit(linalg_vector_norm_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x), 2, dim, keepdim
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        pt_x.requires_grad = True
        pt_out = torch.linalg.vector_norm(pt_x, dim=dim, keepdim=keepdim)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad = pt_x.grad

        if mode == "pynative":
            ms_grad = linalg_vector_norm_backward_func(ms.Tensor(x), dim=dim, keepdim=keepdim)
        else:
            ms_grad = jit(linalg_vector_norm_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x), 2, dim, keepdim
            )

        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape",
    [
        (),
        (5,),
        (3, 4),
        (2, 3, 4),
        (2, 3, 4, 5),
        (1, 2, 3, 4, 5),
        (1, 1, 2, 3, 4, 5),
        (1, 1, 1, 2, 3, 4, 5),
        (1, 1, 1, 1, 2, 3, 4, 5),
    ],
)
def test_linalg_vector_norm_shape_coverage(mode, shape):
    """
    Feature: Shape coverage test (0D to 8D)
    Description: Test linalg.vector_norm with different input shapes from 0D to 8D
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(4)
    dtype = np.float32
    x = generate_random_input(shape, dtype) if shape else np.array(2.5, dtype=dtype)

    pt_x = torch.tensor(x, dtype=torch.float32)
    expect = torch.linalg.vector_norm(pt_x)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linalg_vector_norm_forward_func(ms.Tensor(x))
    else:
        output = jit(linalg_vector_norm_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x)
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        pt_x.requires_grad = True
        pt_out = torch.linalg.vector_norm(pt_x)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad = pt_x.grad

        if mode == "pynative":
            ms_grad = linalg_vector_norm_backward_func(ms.Tensor(x))
        else:
            ms_grad = jit(linalg_vector_norm_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x)
            )

        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_linalg_vector_norm_nan_inf(mode):
    """
    Feature: NaN and Inf value handling test
    Description: Test linalg.vector_norm with NaN and Inf values in input
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(5)
    dtype = np.float32
    x = generate_random_input((3, 4, 5), dtype)
    x[0, 0, 0] = float("nan")
    x[1, 1, 1] = float("inf")
    x[2, 2, 2] = -float("inf")

    pt_x = torch.tensor(x, dtype=torch.float32)
    expect = torch.linalg.vector_norm(pt_x)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linalg_vector_norm_forward_func(ms.Tensor(x))
    else:
        output = jit(linalg_vector_norm_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x)
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_linalg_vector_norm_empty_tensor(mode):
    """
    Feature: Empty tensor support
    Description: Test linalg.vector_norm with empty tensors
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(6)
    dtype = np.float32
    x = np.array([], dtype=dtype).reshape(0, 4)

    pt_x = torch.tensor(x, dtype=torch.float32)
    expect = torch.linalg.vector_norm(pt_x)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = linalg_vector_norm_forward_func(ms.Tensor(x))
    else:
        output = jit(linalg_vector_norm_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x)
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        pt_x.requires_grad = True
        pt_out = torch.linalg.vector_norm(pt_x)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad = pt_x.grad

        if mode == "pynative":
            ms_grad = linalg_vector_norm_backward_func(ms.Tensor(x))
        else:
            ms_grad = jit(linalg_vector_norm_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x)
            )

        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_linalg_vector_norm_non_contiguous(mode):
    """
    Feature: Non-contiguous memory layout support
    Description: Test linalg.vector_norm with non-contiguous tensors
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(7)
    dtype = np.float32
    x = generate_random_input((4, 5, 6), dtype)

    pt_x = torch.tensor(x, dtype=torch.float32).transpose(0, 2)
    expect = torch.linalg.vector_norm(pt_x)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        ms_x = ms.Tensor(x).transpose(0, 2)
        output = linalg_vector_norm_forward_func(ms_x)
    else:
        ms_x = ms.Tensor(x).transpose(0, 2)
        output = jit(linalg_vector_norm_forward_func, backend="ms_backend", jit_level="O0")(
            ms_x
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        pt_x.requires_grad = True
        pt_out = torch.linalg.vector_norm(pt_x)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad = pt_x.grad

        if mode == "pynative":
            ms_grad = linalg_vector_norm_backward_func(ms_x)
        else:
            ms_grad = jit(linalg_vector_norm_backward_func, backend="ms_backend", jit_level="O0")(
                ms_x
            )

        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)
