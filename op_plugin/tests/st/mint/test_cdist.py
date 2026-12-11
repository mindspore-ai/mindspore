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
""" cdist op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, jit, ops
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray as _allclose_nparray, needs_backward
import torch


def allclose_nparray(data_expected, data_ms, rtol=2e-5, atol=1e-6, equal_nan=True):
    """Compare cdist results with floating-point tolerances."""
    _allclose_nparray(data_expected, data_ms, rtol=rtol, atol=atol, equal_nan=equal_nan)


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_expect_forward_output(x1, x2, p=2.0):
    """Generate expected output using PyTorch cdist."""
    return torch.cdist(x1, x2, p=p)


def cdist_forward_func(x1, x2, p=2.0):
    """Forward function for mint.cdist."""
    return mint.cdist(x1, x2, p=p)


def cdist_backward_func(x1, x2, p=2.0):
    """MindSpore backward (grad) function wrapper."""
    def forward_fn(x1, x2):
        return mint.cdist(x1, x2, p=p)
    return ops.grad(forward_fn, (0, 1))(x1, x2)


def generate_expect_backward_output(x1, x2, grad, p=2.0):
    """Generate expected backward output using PyTorch."""
    x1.requires_grad = True
    x2.requires_grad = True
    out = torch.cdist(x1, x2, p=p)
    out.backward(grad)
    return x1.grad, x2.grad


def generate_ones_grad(shape, dtype):
    """Generate ones gradient for testing."""
    return np.ones(shape).astype(dtype)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_cdist_std(mode):
    """
    Feature: Standard forward and backward features
    Description: Test standard forward and backward functionality of cdist
    Expectation: Expect correct result consistent with PyTorch
    """
    np.random.seed(0)
    dtype = np.float32
    x1 = generate_random_input((5, 3), dtype)
    x2 = generate_random_input((7, 3), dtype)

    pt_x1 = torch.tensor(x1, dtype=torch.float32)
    pt_x2 = torch.tensor(x2, dtype=torch.float32)
    expect = torch.cdist(pt_x1, pt_x2, p=2.0)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cdist_forward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
    else:
        output = jit(cdist_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x1), ms.Tensor(x2), p=2.0
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        pt_x1.requires_grad = True
        pt_x2.requires_grad = True
        pt_out = torch.cdist(pt_x1, pt_x2, p=2.0)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad_x1 = pt_x1.grad
        expect_grad_x2 = pt_x2.grad

        if mode == "pynative":
            ms_grad_x1, ms_grad_x2 = cdist_backward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
        else:
            ms_grad_x1, ms_grad_x2 = jit(cdist_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x1), ms.Tensor(x2), 2.0
            )

        allclose_nparray(expect_grad_x1.detach().numpy(), ms_grad_x1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_x2.detach().numpy(), ms_grad_x2.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cdist_dtype_coverage(mode, dtype):
    """
    Feature: Data type coverage test
    Description: Test cdist with various data types
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(1)
    x1 = generate_random_input((4, 5), dtype)
    x2 = generate_random_input((6, 5), dtype)

    torch_dtype_map = {np.float32: torch.float32, np.float64: torch.float64}
    pt_x1 = torch.tensor(x1, dtype=torch_dtype_map.get(dtype, torch.float32))
    pt_x2 = torch.tensor(x2, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = torch.cdist(pt_x1, pt_x2, p=2.0)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cdist_forward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
    else:
        output = jit(cdist_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x1), ms.Tensor(x2), p=2.0
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        pt_x1.requires_grad = True
        pt_x2.requires_grad = True
        pt_out = torch.cdist(pt_x1, pt_x2, p=2.0)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad_x1 = pt_x1.grad
        expect_grad_x2 = pt_x2.grad

        if mode == "pynative":
            ms_grad_x1, ms_grad_x2 = cdist_backward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
        else:
            ms_grad_x1, ms_grad_x2 = jit(cdist_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x1), ms.Tensor(x2), 2.0
            )

        allclose_nparray(expect_grad_x1.detach().numpy(), ms_grad_x1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_x2.detach().numpy(), ms_grad_x2.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("p", [0.0, 1.0, 1.5, 2.0, 3.0, float("inf")])
def test_cdist_p_values(mode, p):
    """
    Feature: p-norm coverage test
    Description: Test cdist with different p values
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(2)
    dtype = np.float32
    x1 = generate_random_input((3, 4), dtype)
    x2 = generate_random_input((5, 4), dtype)

    pt_x1 = torch.tensor(x1, dtype=torch.float32)
    pt_x2 = torch.tensor(x2, dtype=torch.float32)
    expect = torch.cdist(pt_x1, pt_x2, p=p)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cdist_forward_func(ms.Tensor(x1), ms.Tensor(x2), p=p)
    else:
        output = jit(cdist_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x1), ms.Tensor(x2), p=p
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        pt_x1.requires_grad = True
        pt_x2.requires_grad = True
        pt_out = torch.cdist(pt_x1, pt_x2, p=p)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad_x1 = pt_x1.grad
        expect_grad_x2 = pt_x2.grad

        if mode == "pynative":
            ms_grad_x1, ms_grad_x2 = cdist_backward_func(ms.Tensor(x1), ms.Tensor(x2), p=p)
        else:
            ms_grad_x1, ms_grad_x2 = jit(cdist_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x1), ms.Tensor(x2), p
            )

        allclose_nparray(expect_grad_x1.detach().numpy(), ms_grad_x1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_x2.detach().numpy(), ms_grad_x2.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape_pair",
    [
        ((1, 2), (1, 2)),
        ((2, 3), (2, 3)),
        ((10, 5), (8, 5)),
        ((5, 10), (5, 10)),
        ((1, 100), (1, 100)),
    ],
)
def test_cdist_shape_coverage(mode, shape_pair):
    """
    Feature: Shape coverage test
    Description: Test cdist with different input shapes
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(3)
    dtype = np.float32
    shape1, shape2 = shape_pair
    x1 = generate_random_input(shape1, dtype)
    x2 = generate_random_input(shape2, dtype)

    pt_x1 = torch.tensor(x1, dtype=torch.float32)
    pt_x2 = torch.tensor(x2, dtype=torch.float32)
    expect = torch.cdist(pt_x1, pt_x2, p=2.0)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cdist_forward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
    else:
        output = jit(cdist_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x1), ms.Tensor(x2), p=2.0
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        pt_x1.requires_grad = True
        pt_x2.requires_grad = True
        pt_out = torch.cdist(pt_x1, pt_x2, p=2.0)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad_x1 = pt_x1.grad
        expect_grad_x2 = pt_x2.grad

        if mode == "pynative":
            ms_grad_x1, ms_grad_x2 = cdist_backward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
        else:
            ms_grad_x1, ms_grad_x2 = jit(cdist_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x1), ms.Tensor(x2), 2.0
            )

        allclose_nparray(expect_grad_x1.detach().numpy(), ms_grad_x1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_x2.detach().numpy(), ms_grad_x2.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_cdist_nan_inf(mode):
    """
    Feature: NaN and Inf value handling test
    Description: Test cdist with NaN and Inf values in input
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(4)
    dtype = np.float32
    x1 = generate_random_input((3, 4), dtype)
    x2 = generate_random_input((5, 4), dtype)
    x1[0, 0] = float("nan")
    x2[1, 1] = float("nan")

    pt_x1 = torch.tensor(x1, dtype=torch.float32)
    pt_x2 = torch.tensor(x2, dtype=torch.float32)
    expect = torch.cdist(pt_x1, pt_x2, p=2.0)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cdist_forward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
    else:
        output = jit(cdist_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x1), ms.Tensor(x2), p=2.0
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        pt_x1.requires_grad = True
        pt_x2.requires_grad = True
        pt_out = torch.cdist(pt_x1, pt_x2, p=2.0)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad_x1 = pt_x1.grad
        expect_grad_x2 = pt_x2.grad

        if mode == "pynative":
            ms_grad_x1, ms_grad_x2 = cdist_backward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
        else:
            ms_grad_x1, ms_grad_x2 = jit(cdist_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x1), ms.Tensor(x2), 2.0
            )

        allclose_nparray(expect_grad_x1.detach().numpy(), ms_grad_x1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_x2.detach().numpy(), ms_grad_x2.asnumpy(), equal_nan=True)

    x1_inf = generate_random_input((3, 4), dtype)
    x2_inf = generate_random_input((5, 4), dtype)
    x1_inf[0, 0] = float("inf")
    x2_inf[1, 1] = float("-inf")

    pt_x1_inf = torch.tensor(x1_inf, dtype=torch.float32)
    pt_x2_inf = torch.tensor(x2_inf, dtype=torch.float32)
    expect_inf = torch.cdist(pt_x1_inf, pt_x2_inf, p=2.0)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_inf = cdist_forward_func(ms.Tensor(x1_inf), ms.Tensor(x2_inf), p=2.0)
    else:
        output_inf = jit(cdist_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x1_inf), ms.Tensor(x2_inf), p=2.0
        )

    allclose_nparray(expect_inf.detach().numpy(), output_inf.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        pt_x1_inf.requires_grad = True
        pt_x2_inf.requires_grad = True
        pt_out_inf = torch.cdist(pt_x1_inf, pt_x2_inf, p=2.0)
        grad_output_inf = torch.ones_like(pt_out_inf)
        pt_out_inf.backward(grad_output_inf)
        expect_grad_x1_inf = pt_x1_inf.grad
        expect_grad_x2_inf = pt_x2_inf.grad

        if mode == "pynative":
            ms_grad_x1_inf, ms_grad_x2_inf = cdist_backward_func(
                ms.Tensor(x1_inf), ms.Tensor(x2_inf), p=2.0
            )
        else:
            ms_grad_x1_inf, ms_grad_x2_inf = jit(cdist_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x1_inf), ms.Tensor(x2_inf), 2.0
            )

        allclose_nparray(expect_grad_x1_inf.detach().numpy(), ms_grad_x1_inf.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_x2_inf.detach().numpy(), ms_grad_x2_inf.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_cdist_identical_inputs(mode):
    """
    Feature: Identical inputs handling test
    Description: Test cdist when x1 and x2 are identical
    Expectation: Diagonal should be zero and results match PyTorch
    """
    np.random.seed(5)
    dtype = np.float32
    x = generate_random_input((5, 3), dtype)

    pt_x = torch.tensor(x, dtype=torch.float32)
    expect = torch.cdist(pt_x, pt_x, p=2.0)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cdist_forward_func(ms.Tensor(x), ms.Tensor(x), p=2.0)
    else:
        output = jit(cdist_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x), ms.Tensor(x), p=2.0
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert np.allclose(np.diag(output.asnumpy()), 0.0)

    if needs_backward(dtype):
        pt_x1 = torch.tensor(x, dtype=torch.float32)
        pt_x2 = torch.tensor(x, dtype=torch.float32)
        pt_x1.requires_grad = True
        pt_x2.requires_grad = True
        pt_out = torch.cdist(pt_x1, pt_x2, p=2.0)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad_x1 = pt_x1.grad
        expect_grad_x2 = pt_x2.grad

        if mode == "pynative":
            ms_grad_x1, ms_grad_x2 = cdist_backward_func(ms.Tensor(x), ms.Tensor(x), p=2.0)
        else:
            ms_grad_x1, ms_grad_x2 = jit(cdist_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x), ms.Tensor(x), 2.0
            )

        allclose_nparray(expect_grad_x1.detach().numpy(), ms_grad_x1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_x2.detach().numpy(), ms_grad_x2.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_cdist_zero_distance(mode):
    """
    Feature: Zero distance handling test
    Description: Test cdist when x1 and x2 are the same set of vectors
    Expectation: Diagonal elements should be zero
    """
    np.random.seed(6)
    dtype = np.float32
    x1 = generate_random_input((3, 4), dtype)
    x2 = x1.copy()

    pt_x1 = torch.tensor(x1, dtype=torch.float32)
    pt_x2 = torch.tensor(x2, dtype=torch.float32)
    expect = torch.cdist(pt_x1, pt_x2, p=2.0)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cdist_forward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
    else:
        output = jit(cdist_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x1), ms.Tensor(x2), p=2.0
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert np.allclose(np.diag(output.asnumpy()), 0.0)

    if needs_backward(dtype):
        pt_x1.requires_grad = True
        pt_x2.requires_grad = True
        pt_out = torch.cdist(pt_x1, pt_x2, p=2.0)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad_x1 = pt_x1.grad
        expect_grad_x2 = pt_x2.grad

        if mode == "pynative":
            ms_grad_x1, ms_grad_x2 = cdist_backward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
        else:
            ms_grad_x1, ms_grad_x2 = jit(cdist_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x1), ms.Tensor(x2), 2.0
            )

        allclose_nparray(expect_grad_x1.detach().numpy(), ms_grad_x1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_x2.detach().numpy(), ms_grad_x2.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_cdist_large_dimension(mode):
    """
    Feature: Large dimension support test
    Description: Test cdist with high-dimensional vectors
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(7)
    dtype = np.float32
    x1 = generate_random_input((3, 100), dtype)
    x2 = generate_random_input((5, 100), dtype)

    pt_x1 = torch.tensor(x1, dtype=torch.float32)
    pt_x2 = torch.tensor(x2, dtype=torch.float32)
    expect = torch.cdist(pt_x1, pt_x2, p=2.0)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cdist_forward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
    else:
        output = jit(cdist_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x1), ms.Tensor(x2), p=2.0
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        pt_x1.requires_grad = True
        pt_x2.requires_grad = True
        pt_out = torch.cdist(pt_x1, pt_x2, p=2.0)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad_x1 = pt_x1.grad
        expect_grad_x2 = pt_x2.grad

        if mode == "pynative":
            ms_grad_x1, ms_grad_x2 = cdist_backward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
        else:
            ms_grad_x1, ms_grad_x2 = jit(cdist_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x1), ms.Tensor(x2), 2.0
            )

        allclose_nparray(expect_grad_x1.detach().numpy(), ms_grad_x1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_x2.detach().numpy(), ms_grad_x2.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_cdist_non_contiguous(mode):
    """
    Feature: Non-contiguous input support test
    Description: Test cdist with non-contiguous tensor input
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(8)
    dtype = np.float32
    x1_base = generate_random_input((4, 3, 5), dtype)
    x2_base = generate_random_input((4, 6, 5), dtype)

    pt_x1 = torch.tensor(x1_base, dtype=torch.float32)[:, ::1, :]
    pt_x1 = pt_x1[0]
    pt_x2 = torch.tensor(x2_base, dtype=torch.float32)[:, ::1, :]
    pt_x2 = pt_x2[0]

    ms_x1 = ms.Tensor(x1_base)[0]
    ms_x2 = ms.Tensor(x2_base)[0]

    expect = torch.cdist(pt_x1, pt_x2, p=2.0)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cdist_forward_func(ms_x1, ms_x2, p=2.0)
    else:
        output = jit(cdist_forward_func, backend="ms_backend", jit_level="O0")(
            ms_x1, ms_x2, p=2.0
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        pt_x1.requires_grad = True
        pt_x2.requires_grad = True
        pt_out = torch.cdist(pt_x1, pt_x2, p=2.0)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad_x1 = pt_x1.grad
        expect_grad_x2 = pt_x2.grad

        if mode == "pynative":
            ms_grad_x1, ms_grad_x2 = cdist_backward_func(ms_x1, ms_x2, p=2.0)
        else:
            ms_grad_x1, ms_grad_x2 = jit(cdist_backward_func, backend="ms_backend", jit_level="O0")(
                ms_x1, ms_x2, 2.0
            )

        allclose_nparray(expect_grad_x1.detach().numpy(), ms_grad_x1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_x2.detach().numpy(), ms_grad_x2.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_cdist_mixed_shapes(mode):
    """
    Feature: Asymmetric shape support test
    Description: Test cdist with different P and R dimensions
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(9)
    dtype = np.float32
    x1 = generate_random_input((10, 8), dtype)
    x2 = generate_random_input((3, 8), dtype)

    pt_x1 = torch.tensor(x1, dtype=torch.float32)
    pt_x2 = torch.tensor(x2, dtype=torch.float32)
    expect = torch.cdist(pt_x1, pt_x2, p=2.0)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cdist_forward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
    else:
        output = jit(cdist_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x1), ms.Tensor(x2), p=2.0
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert output.shape == (10, 3)

    if needs_backward(dtype):
        pt_x1.requires_grad = True
        pt_x2.requires_grad = True
        pt_out = torch.cdist(pt_x1, pt_x2, p=2.0)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad_x1 = pt_x1.grad
        expect_grad_x2 = pt_x2.grad

        if mode == "pynative":
            ms_grad_x1, ms_grad_x2 = cdist_backward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
        else:
            ms_grad_x1, ms_grad_x2 = jit(cdist_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x1), ms.Tensor(x2), 2.0
            )

        allclose_nparray(expect_grad_x1.detach().numpy(), ms_grad_x1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_x2.detach().numpy(), ms_grad_x2.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_cdist_single_vector(mode):
    """
    Feature: Single vector support test
    Description: Test cdist with single vector inputs
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(10)
    dtype = np.float32
    x1 = generate_random_input((1, 10), dtype)
    x2 = generate_random_input((5, 10), dtype)

    pt_x1 = torch.tensor(x1, dtype=torch.float32)
    pt_x2 = torch.tensor(x2, dtype=torch.float32)
    expect = torch.cdist(pt_x1, pt_x2, p=2.0)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cdist_forward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
    else:
        output = jit(cdist_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x1), ms.Tensor(x2), p=2.0
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert output.shape == (1, 5)

    if needs_backward(dtype):
        pt_x1.requires_grad = True
        pt_x2.requires_grad = True
        pt_out = torch.cdist(pt_x1, pt_x2, p=2.0)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad_x1 = pt_x1.grad
        expect_grad_x2 = pt_x2.grad

        if mode == "pynative":
            ms_grad_x1, ms_grad_x2 = cdist_backward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
        else:
            ms_grad_x1, ms_grad_x2 = jit(cdist_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x1), ms.Tensor(x2), 2.0
            )

        allclose_nparray(expect_grad_x1.detach().numpy(), ms_grad_x1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_x2.detach().numpy(), ms_grad_x2.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("p", [1.0, 2.0])
def test_cdist_all_zeros(mode, p):
    """
    Feature: All-zero input handling test
    Description: Test cdist with all-zero input vectors
    Expectation: Output should be all zeros and match PyTorch
    """
    np.random.seed(11)
    dtype = np.float32
    x1 = np.zeros((3, 4), dtype=dtype)
    x2 = np.zeros((5, 4), dtype=dtype)

    pt_x1 = torch.tensor(x1, dtype=torch.float32)
    pt_x2 = torch.tensor(x2, dtype=torch.float32)
    expect = torch.cdist(pt_x1, pt_x2, p=p)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cdist_forward_func(ms.Tensor(x1), ms.Tensor(x2), p=p)
    else:
        output = jit(cdist_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x1), ms.Tensor(x2), p=p
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    assert np.allclose(output.asnumpy(), 0.0)

    if needs_backward(dtype):
        pt_x1.requires_grad = True
        pt_x2.requires_grad = True
        pt_out = torch.cdist(pt_x1, pt_x2, p=p)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad_x1 = pt_x1.grad
        expect_grad_x2 = pt_x2.grad

        if mode == "pynative":
            ms_grad_x1, ms_grad_x2 = cdist_backward_func(ms.Tensor(x1), ms.Tensor(x2), p=p)
        else:
            ms_grad_x1, ms_grad_x2 = jit(cdist_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x1), ms.Tensor(x2), p
            )

        allclose_nparray(expect_grad_x1.detach().numpy(), ms_grad_x1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_x2.detach().numpy(), ms_grad_x2.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_cdist_very_small_values(mode):
    """
    Feature: Small value handling test
    Description: Test cdist with very small values near zero
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(12)
    dtype = np.float32
    x1 = generate_random_input((3, 4), dtype) * 1e-8
    x2 = generate_random_input((5, 4), dtype) * 1e-8

    pt_x1 = torch.tensor(x1, dtype=torch.float32)
    pt_x2 = torch.tensor(x2, dtype=torch.float32)
    expect = torch.cdist(pt_x1, pt_x2, p=2.0)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cdist_forward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
    else:
        output = jit(cdist_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x1), ms.Tensor(x2), p=2.0
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        pt_x1.requires_grad = True
        pt_x2.requires_grad = True
        pt_out = torch.cdist(pt_x1, pt_x2, p=2.0)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad_x1 = pt_x1.grad
        expect_grad_x2 = pt_x2.grad

        if mode == "pynative":
            ms_grad_x1, ms_grad_x2 = cdist_backward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
        else:
            ms_grad_x1, ms_grad_x2 = jit(cdist_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x1), ms.Tensor(x2), 2.0
            )

        allclose_nparray(expect_grad_x1.detach().numpy(), ms_grad_x1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_x2.detach().numpy(), ms_grad_x2.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_cdist_very_large_values(mode):
    """
    Feature: Large value handling test
    Description: Test cdist with very large values
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(13)
    dtype = np.float32
    x1 = generate_random_input((3, 4), dtype) * 1e6
    x2 = generate_random_input((5, 4), dtype) * 1e6

    pt_x1 = torch.tensor(x1, dtype=torch.float32)
    pt_x2 = torch.tensor(x2, dtype=torch.float32)
    expect = torch.cdist(pt_x1, pt_x2, p=2.0)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cdist_forward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
    else:
        output = jit(cdist_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x1), ms.Tensor(x2), p=2.0
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        pt_x1.requires_grad = True
        pt_x2.requires_grad = True
        pt_out = torch.cdist(pt_x1, pt_x2, p=2.0)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad_x1 = pt_x1.grad
        expect_grad_x2 = pt_x2.grad

        if mode == "pynative":
            ms_grad_x1, ms_grad_x2 = cdist_backward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
        else:
            ms_grad_x1, ms_grad_x2 = jit(cdist_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x1), ms.Tensor(x2), 2.0
            )

        allclose_nparray(expect_grad_x1.detach().numpy(), ms_grad_x1.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_x2.detach().numpy(), ms_grad_x2.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_cdist_large_tensors(mode):
    """
    Feature: Large tensor support test
    Description: Test cdist with large tensors
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(14)
    dtype = np.float32
    x1 = generate_random_input((50, 20), dtype)
    x2 = generate_random_input((60, 20), dtype)

    pt_x1 = torch.tensor(x1, dtype=torch.float32)
    pt_x2 = torch.tensor(x2, dtype=torch.float32)
    expect = torch.cdist(pt_x1, pt_x2, p=2.0)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = cdist_forward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
    else:
        output = jit(cdist_forward_func, backend="ms_backend", jit_level="O0")(
            ms.Tensor(x1), ms.Tensor(x2), p=2.0
        )

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        pt_x1.requires_grad = True
        pt_x2.requires_grad = True
        pt_out = torch.cdist(pt_x1, pt_x2, p=2.0)
        grad_output = torch.ones_like(pt_out)
        pt_out.backward(grad_output)
        expect_grad_x1 = pt_x1.grad
        expect_grad_x2 = pt_x2.grad

        if mode == "pynative":
            ms_grad_x1, ms_grad_x2 = cdist_backward_func(ms.Tensor(x1), ms.Tensor(x2), p=2.0)
        else:
            ms_grad_x1, ms_grad_x2 = jit(cdist_backward_func, backend="ms_backend", jit_level="O0")(
                ms.Tensor(x1), ms.Tensor(x2), 2.0
            )

        allclose_nparray(
            expect_grad_x1.detach().numpy(), ms_grad_x1.asnumpy(), rtol=1e-5, atol=1e-5, equal_nan=True
        )
        allclose_nparray(
            expect_grad_x2.detach().numpy(), ms_grad_x2.asnumpy(), rtol=1e-5, atol=1e-5, equal_nan=True
        )
