#!/usr/bin/env python3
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
"""sort op test case"""
# pylint: disable=unused-variable
import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import context, jit, mint, ops, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def _set_mode(mode):
    """Set MindSpore execution mode."""
    ms.set_device("CPU")
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_random_input(shape, dtype):
    """Generate random input data."""
    if dtype in [np.int32, np.int64]:
        return np.random.randint(-100, 100, size=shape).astype(dtype)
    return np.random.uniform(-10, 10, size=shape).astype(dtype)


def generate_expect_forward_output(x, dim=-1, descending=False, stable=False):
    """Generate expected forward output using PyTorch (values, indices)."""
    return torch.sort(x, dim=dim, descending=descending, stable=stable)


def sort_forward_func(x, dim=-1, descending=False, stable=False):
    """MindSpore sort forward wrapper. Returns (values, indices)."""
    return mint.sort(x, dim=dim, descending=descending, stable=stable)


KBK_SORT_FORWARD = jit(sort_forward_func, backend="ms_backend", jit_level="O0")


def sort_forward(mode, x, dim=-1, descending=False, stable=False):
    """Run sort forward under pynative/KBK mode."""
    if mode == "pynative":
        return sort_forward_func(x, dim=dim, descending=descending, stable=stable)
    return KBK_SORT_FORWARD(x, dim=dim, descending=descending, stable=stable)


def sort_backward_func(x, grad_values, dim=-1, descending=False, stable=False):
    """MindSpore sort backward: gradient of input w.r.t. values output (sens_param=True)."""

    def values_only(x_in):
        return mint.sort(x_in, dim=dim, descending=descending, stable=stable)[0]

    grad_net = ops.grad(values_only, (0,), sens_param=True)
    return grad_net(x, grad_values)


def _sort_backward_jit_fn(x, gv, dim, descending, stable):
    """Single backward fn for KBK; dim/descending/stable are traced per call."""
    def values_only(x_in):
        return mint.sort(x_in, dim=dim, descending=descending, stable=stable)[0]
    grad_net = ops.grad(values_only, (0,), sens_param=True)
    return grad_net(x, gv)


KBK_SORT_BACKWARD = jit(_sort_backward_jit_fn, backend="ms_backend", jit_level="O0")


def sort_backward(mode, x, grad_values, dim=-1, descending=False, stable=False):
    """Run sort backward under pynative/KBK mode (gradient through values)."""
    if mode == "pynative":
        return sort_backward_func(x, grad_values, dim=dim, descending=descending, stable=stable)
    return KBK_SORT_BACKWARD(x, grad_values, dim, descending, stable)


def generate_expect_backward_output(x, grad_values, dim=-1, descending=False, stable=False):
    """Generate expected gradient w.r.t. input using PyTorch (backward through values)."""
    x_leaf = x.detach().clone().requires_grad_(True)
    values, indices = torch.sort(x_leaf, dim=dim, descending=descending, stable=stable)
    values.backward(grad_values)
    return x_leaf.grad


def _run_backward_and_compare(
    mode, ms_x, torch_x, grad_values_np, dim, descending, stable,
    torch_dtype=torch.float32,
):
    """Run backward and compare to PyTorch (KBK supports any dim/descending/stable)."""
    grad_values_torch = torch.tensor(grad_values_np, dtype=torch_dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, grad_values_torch, dim=dim, descending=descending, stable=stable
    )
    ms_grad_values = ms.Tensor(grad_values_np, dtype=ms_x.dtype)
    out_grad = sort_backward(
        mode, ms_x, ms_grad_values, dim=dim, descending=descending, stable=stable
    )
    allclose_nparray(expect_grad.detach().numpy(), out_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_sort_std(mode):
    """
    Feature: standard forward and backward features.
    Description: test sort with typical parameters; backward through values.
    Expectation: values, indices and input gradient match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((4, 5, 6), np.float32)
    dim = 1
    descending = False
    stable = False
    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect_values, expect_indices = generate_expect_forward_output(
        torch_x, dim=dim, descending=descending, stable=stable
    )
    ms_x = ms.Tensor(x_np)
    out_values, out_indices = sort_forward(
        mode, ms_x, dim=dim, descending=descending, stable=stable
    )
    allclose_nparray(expect_values.detach().numpy(), out_values.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_indices.detach().numpy(), out_indices.asnumpy(), rtol=0, atol=0)
    grad_values_np = np.ones_like(x_np, dtype=np.float32)
    grad_values_torch = torch.tensor(grad_values_np, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, grad_values_torch, dim=dim, descending=descending, stable=stable
    )
    ms_grad_values = ms.Tensor(grad_values_np)
    out_grad = sort_backward(
        mode, ms_x, ms_grad_values, dim=dim, descending=descending, stable=stable
    )
    allclose_nparray(expect_grad.detach().numpy(), out_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int32, np.int64])
def test_sort_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for sort operator.
    Description: test sort with various dtypes; backward for float types.
    Expectation: values, indices and (for float) input gradient match PyTorch.
    """
    _set_mode(mode)
    x_np = generate_random_input((3, 4, 5), dtype)
    torch_dtype = getattr(torch, dtype.__name__)
    ms_dtype = getattr(ms, dtype.__name__)
    dim = 1
    descending = False
    stable = False
    torch_x = torch.tensor(x_np, dtype=torch_dtype)
    expect_values, expect_indices = generate_expect_forward_output(
        torch_x, dim=dim, descending=descending, stable=stable
    )
    ms_x = ms.Tensor(x_np, dtype=ms_dtype)
    out_values, out_indices = sort_forward(
        mode, ms_x, dim=dim, descending=descending, stable=stable
    )
    allclose_nparray(expect_values.detach().numpy(), out_values.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_indices.detach().numpy(), out_indices.asnumpy(), rtol=0, atol=0)
    if np.issubdtype(dtype, np.floating):
        grad_values_np = np.ones_like(x_np, dtype=dtype)
        grad_values_torch = torch.tensor(grad_values_np, dtype=torch_dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, grad_values_torch, dim=dim, descending=descending, stable=stable
        )
        ms_grad_values = ms.Tensor(grad_values_np, dtype=ms_dtype)
        out_grad = sort_backward(
            mode, ms_x, ms_grad_values, dim=dim, descending=descending, stable=stable
        )
        allclose_nparray(expect_grad.detach().numpy(), out_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dim", [0, 1, -1])
def test_sort_dim(mode, dim):
    """
    Feature: sort along different dimensions; forward and backward in one function.
    Description: test sort with dim in [0, 1, -1].
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((4, 5, 6), np.float32)
    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect_values, expect_indices = generate_expect_forward_output(torch_x, dim=dim)
    ms_x = ms.Tensor(x_np)
    out_values, out_indices = sort_forward(mode, ms_x, dim=dim)
    allclose_nparray(expect_values.detach().numpy(), out_values.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_indices.detach().numpy(), out_indices.asnumpy(), rtol=0, atol=0)
    grad_values_np = np.ones_like(x_np, dtype=np.float32)
    _run_backward_and_compare(mode, ms_x, torch_x, grad_values_np, dim, False, False)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("descending", [True, False])
def test_sort_descending(mode, descending):
    """
    Feature: sort ascending vs descending; forward and backward in one function.
    Description: test sort with descending True/False.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((3, 4), np.float32)
    dim = -1
    stable = False
    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect_values, expect_indices = generate_expect_forward_output(
        torch_x, dim=dim, descending=descending, stable=stable
    )
    ms_x = ms.Tensor(x_np)
    out_values, out_indices = sort_forward(
        mode, ms_x, dim=dim, descending=descending, stable=stable
    )
    allclose_nparray(expect_values.detach().numpy(), out_values.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_indices.detach().numpy(), out_indices.asnumpy(), rtol=0, atol=0)
    grad_values_np = np.ones_like(x_np, dtype=np.float32)
    _run_backward_and_compare(
        mode, ms_x, torch_x, grad_values_np, dim, descending, stable
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("stable", [True, False])
def test_sort_stable(mode, stable):
    """
    Feature: stable sort; forward and backward in one function.
    Description: test sort with stable True/False.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((2, 5), np.float32)
    dim = 1
    descending = False
    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect_values, expect_indices = generate_expect_forward_output(
        torch_x, dim=dim, descending=descending, stable=stable
    )
    ms_x = ms.Tensor(x_np)
    out_values, out_indices = sort_forward(
        mode, ms_x, dim=dim, descending=descending, stable=stable
    )
    allclose_nparray(expect_values.detach().numpy(), out_values.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_indices.detach().numpy(), out_indices.asnumpy(), rtol=0, atol=0)
    grad_values_np = np.ones_like(x_np, dtype=np.float32)
    _run_backward_and_compare(
        mode, ms_x, torch_x, grad_values_np, dim, descending, stable
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_sort_non_contiguous(mode):
    """
    Feature: non-contiguous input support.
    Description: test sort with non-contiguous tensor using transpose; forward and backward.
    Expectation: results match PyTorch implementation (SKILL: non-contiguous with backward).
    """
    _set_mode(mode)
    x_np = generate_random_input((3, 4, 5), np.float32)
    torch_x_base = torch.tensor(x_np, dtype=torch.float32)
    torch_x = torch_x_base.transpose(0, 1)
    assert not torch_x.is_contiguous()
    ms_x_base = ms.Tensor(x_np)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()
    dim = 1
    descending = False
    stable = False
    expect_values, expect_indices = generate_expect_forward_output(
        torch_x, dim=dim, descending=descending, stable=stable
    )
    out_values, out_indices = sort_forward(
        mode, ms_x, dim=dim, descending=descending, stable=stable
    )
    allclose_nparray(expect_values.detach().numpy(), out_values.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_indices.detach().numpy(), out_indices.asnumpy(), rtol=0, atol=0)
    grad_values_np = np.ones_like(out_values.asnumpy(), dtype=np.float32)
    grad_values_torch = torch.tensor(grad_values_np, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, grad_values_torch, dim=dim, descending=descending, stable=stable
    )
    ms_grad_values = ms.Tensor(grad_values_np)
    out_grad = sort_backward(
        mode, ms_x, ms_grad_values, dim=dim, descending=descending, stable=stable
    )
    allclose_nparray(expect_grad.detach().numpy(), out_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_sort_empty_tensor(mode):
    """
    Feature: empty tensor support; forward and backward in one function.
    Description: test sort with empty tensor shapes.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    empty_shapes = [(0,), (0, 3, 4), (2, 0, 4)]
    dim = 0
    descending = False
    stable = False
    for shape in empty_shapes:
        x_np = np.empty(shape, dtype=np.float32)
        torch_x = torch.tensor(x_np, dtype=torch.float32)
        expect_values, expect_indices = generate_expect_forward_output(
            torch_x, dim=dim, descending=descending, stable=stable
        )
        ms_x = ms.Tensor(x_np)
        out_values, out_indices = sort_forward(
            mode, ms_x, dim=dim, descending=descending, stable=stable
        )
        allclose_nparray(expect_values.detach().numpy(), out_values.asnumpy(), rtol=0, atol=0)
        allclose_nparray(expect_indices.detach().numpy(), out_indices.asnumpy(), rtol=0, atol=0)
        grad_values_np = np.ones_like(x_np, dtype=np.float32)
        _run_backward_and_compare(
            mode, ms_x, torch_x, grad_values_np, dim, descending, stable
        )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_sort_special_values(mode):
    """
    Feature: special values handling; forward and backward in one function.
    Description: test sort with inf, -inf, nan values.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = np.array([1.0, np.inf, -np.inf, np.nan, 2.0, np.nan], dtype=np.float32)
    dim = 0
    descending = False
    stable = False
    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect_values, expect_indices = generate_expect_forward_output(
        torch_x, dim=dim, descending=descending, stable=stable
    )
    ms_x = ms.Tensor(x_np)
    out_values, out_indices = sort_forward(
        mode, ms_x, dim=dim, descending=descending, stable=stable
    )
    allclose_nparray(
        expect_values.detach().numpy(), out_values.asnumpy(),
        rtol=0, atol=0, equal_nan=True
    )
    allclose_nparray(expect_indices.detach().numpy(), out_indices.asnumpy(), rtol=0, atol=0)
    grad_values_np = np.ones_like(x_np, dtype=np.float32)
    _run_backward_and_compare(
        mode, ms_x, torch_x, grad_values_np, dim, descending, stable
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dim", [0, 1, 2, -1, -2])
@pytest.mark.parametrize("descending", [True, False])
@pytest.mark.parametrize("stable", [True, False])
def test_sort_params(mode, dim, descending, stable):
    """
    Feature: dim, descending and stable parameter coverage; forward and backward in one function.
    Description: test sort with different dim, descending and stable values.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((3, 4, 5), np.float32)
    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect_values, expect_indices = generate_expect_forward_output(
        torch_x, dim=dim, descending=descending, stable=stable
    )
    ms_x = ms.Tensor(x_np)
    out_values, out_indices = sort_forward(
        mode, ms_x, dim=dim, descending=descending, stable=stable
    )
    allclose_nparray(expect_values.detach().numpy(), out_values.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_indices.detach().numpy(), out_indices.asnumpy(), rtol=0, atol=0)
    grad_values_np = np.ones_like(x_np, dtype=np.float32)
    _run_backward_and_compare(
        mode, ms_x, torch_x, grad_values_np, dim, descending, stable
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("ndim", [1, 2, 3, 4, 5, 6, 7, 8])
def test_sort_dim_coverage(mode, ndim):
    """
    Feature: input dimensionality coverage.
    Description: test sort with inputs from 1D to 8D (0D skipped: indices may be scalar).
    Expectation: behavior aligns with torch for supported dimensions.
    """
    _set_mode(mode)
    if ndim == 1:
        shape = (5,)
    elif ndim == 2:
        shape = (3, 4)
    elif ndim == 3:
        shape = (2, 3, 4)
    elif ndim == 4:
        shape = (2, 3, 4, 5)
    elif ndim == 5:
        shape = (2, 3, 4, 5, 2)
    elif ndim == 6:
        shape = (2, 3, 4, 5, 2, 2)
    elif ndim == 7:
        shape = (2, 3, 4, 5, 2, 2, 2)
    else:
        shape = (2, 3, 4, 5, 2, 2, 2, 2)
    x_np = generate_random_input(shape, np.float32)
    dim = 0 if ndim <= 1 else -1
    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect_values, expect_indices = generate_expect_forward_output(
        torch_x, dim=dim, descending=False, stable=False
    )
    ms_x = ms.Tensor(x_np)
    out_values, out_indices = sort_forward(mode, ms_x, dim=dim, descending=False, stable=False)
    allclose_nparray(expect_values.detach().numpy(), out_values.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_indices.detach().numpy(), out_indices.asnumpy(), rtol=0, atol=0)
    grad_values_np = np.ones_like(x_np, dtype=np.float32)
    _run_backward_and_compare(
        mode, ms_x, torch_x, grad_values_np, dim, False, False
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_sort_vmap(mode, batch_size):
    """
    Feature: vmap support with various batch sizes.
    Description: test sort with vmap over batch dimension.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((batch_size, 4, 5), np.float32)
    dim = 1
    descending = False
    stable = False
    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect_v_list = []
    expect_i_list = []
    for i in range(batch_size):
        v, idx = torch.sort(torch_x[i], dim=dim, descending=descending, stable=stable)
        expect_v_list.append(v)
        expect_i_list.append(idx)
    expect_values = torch.stack(expect_v_list)
    expect_indices = torch.stack(expect_i_list)
    ms_x = ms.Tensor(x_np)
    def sort_single(x_single):
        return mint.sort(x_single, dim=dim, descending=descending, stable=stable)

    if mode == "pynative":
        vmap_fn = vmap(sort_single, in_axes=0, out_axes=(0, 0))
    else:
        vmap_fn = vmap(
            jit(sort_single, backend="ms_backend", jit_level="O0"),
            in_axes=0,
            out_axes=(0, 0),
        )
    out_values, out_indices = vmap_fn(ms_x)
    allclose_nparray(expect_values.detach().numpy(), out_values.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_indices.detach().numpy(), out_indices.asnumpy(), rtol=0, atol=0)
    grad_values_np = np.ones((batch_size, 4, 5), dtype=np.float32)
    _run_backward_and_compare(
        mode, ms_x, torch_x, grad_values_np, dim, descending, stable
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_sort_dynamic_shape(mode):
    """
    Feature: dynamic shape support.
    Description: compile once with dynamic shape and run with different sizes.
    Expectation: results match PyTorch implementation.
    """
    dim = 1
    descending = False
    stable = False
    if mode == "KBK":
        _set_mode(mode)
        def fn(inp):
            return mint.sort(inp, dim=dim, descending=descending, stable=stable)
        dyn_fn = jit(
            fn,
            backend="ms_backend",
            jit_level="O0",
            input_signature=(ms.Tensor(shape=[None, 4, 5], dtype=ms.float32),),
        )
        ms_forward = dyn_fn
    else:
        _set_mode(mode)
        def ms_forward(inp):
            return mint.sort(inp, dim=dim, descending=descending, stable=stable)
    for n in [2, 5, 10]:
        x_np = generate_random_input((n, 4, 5), np.float32)
        torch_x = torch.tensor(x_np, dtype=torch.float32)
        expect_values, expect_indices = generate_expect_forward_output(
            torch_x, dim=dim, descending=descending, stable=stable
        )
        ms_x = ms.Tensor(x_np)
        out_values, out_indices = ms_forward(ms_x)
        allclose_nparray(expect_values.detach().numpy(), out_values.asnumpy(), rtol=0, atol=0)
        allclose_nparray(expect_indices.detach().numpy(), out_indices.asnumpy(), rtol=0, atol=0)
        grad_values_np = np.ones_like(x_np, dtype=np.float32)
        _run_backward_and_compare(
            mode, ms_x, torch_x, grad_values_np, dim, descending, stable
        )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_sort_all_equal_values(mode):
    """
    Feature: all equal values handling; forward and backward in one function.
    Description: test sort with all equal values (stable sort preserves order).
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32)
    dim = 0
    descending = False
    stable = True
    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect_values, expect_indices = generate_expect_forward_output(
        torch_x, dim=dim, descending=descending, stable=stable
    )
    ms_x = ms.Tensor(x_np)
    out_values, out_indices = sort_forward(
        mode, ms_x, dim=dim, descending=descending, stable=stable
    )
    allclose_nparray(expect_values.detach().numpy(), out_values.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_indices.detach().numpy(), out_indices.asnumpy(), rtol=0, atol=0)
    grad_values_np = np.ones_like(x_np, dtype=np.float32)
    _run_backward_and_compare(
        mode, ms_x, torch_x, grad_values_np, dim, descending, stable
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_sort_large_tensor(mode):
    """
    Feature: large tensor support; forward and backward in one function.
    Description: test sort with large input tensor.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((100, 200, 50), np.float32)
    dim = 2
    descending = False
    stable = False
    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect_values, expect_indices = generate_expect_forward_output(
        torch_x, dim=dim, descending=descending, stable=stable
    )
    ms_x = ms.Tensor(x_np)
    out_values, out_indices = sort_forward(
        mode, ms_x, dim=dim, descending=descending, stable=stable
    )
    allclose_nparray(expect_values.detach().numpy(), out_values.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_indices.detach().numpy(), out_indices.asnumpy(), rtol=0, atol=0)
    grad_values_np = np.ones_like(x_np, dtype=np.float32)
    _run_backward_and_compare(
        mode, ms_x, torch_x, grad_values_np, dim, descending, stable
    )
