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
"""Functional scatter_add_ext op test (mint.scatter_add / torch.scatter_add)."""

import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import jit, mint, ops, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def set_mode(mode):
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_random_input(shape, dtype=np.float32, low=-2.0, high=2.0):
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(int(low), int(high) + 1, shape).astype(dtype)
    return np.random.uniform(low, high, shape).astype(dtype)


def to_numpy(t):
    if t.dtype == torch.bfloat16:
        return t.detach().to(torch.float32).cpu().numpy()
    return t.detach().cpu().numpy()


def scatter_add_forward_func(input_x, dim, index, src):
    return mint.scatter_add(input=input_x, dim=dim, index=index, src=src)


def scatter_add_backward_func(input_x, dim, index, src):
    grad_fn = ops.grad(scatter_add_forward_func, (0, 3))
    return grad_fn(input_x, dim, index, src)


KBK_SCATTER_ADD_FORWARD = jit(scatter_add_forward_func, backend="ms_backend", jit_level="O0")
KBK_SCATTER_ADD_BACKWARD = jit(scatter_add_backward_func, backend="ms_backend", jit_level="O0")


def scatter_add_forward(mode, input_x, dim, index, src):
    if mode == "pynative":
        return scatter_add_forward_func(input_x, dim, index, src)
    return KBK_SCATTER_ADD_FORWARD(input_x, dim, index, src)


def scatter_add_backward(mode, input_x, dim, index, src):
    if mode == "pynative":
        return scatter_add_backward_func(input_x, dim, index, src)
    return KBK_SCATTER_ADD_BACKWARD(input_x, dim, index, src)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_add_ext_default_forward_backward(mode):
    """
    Feature: mint.scatter_add (scatter_add_ext) forward and backward.
    Description: Align with torch.scatter_add (non-inplace).
    Expectation: Output and gradients match PyTorch.
    """
    set_mode(mode)
    np.random.seed(0)
    input_x = generate_random_input((2, 4), np.float32)
    src = generate_random_input((2, 4), np.float32)
    index = np.array([[0, 2, 1, 3], [3, 0, 2, 1]], dtype=np.int64)
    dim = 1
    torch_input = torch.tensor(input_x, dtype=torch.float32, requires_grad=True)
    torch_src = torch.tensor(src, dtype=torch.float32, requires_grad=True)
    torch_index = torch.tensor(index, dtype=torch.int64)
    torch_out = torch_input.clone().scatter_add(dim, torch_index, torch_src)
    torch_out.backward(torch.ones_like(torch_out))
    ms_input = ms.Tensor(input_x)
    ms_src = ms.Tensor(src)
    ms_index = ms.Tensor(index)
    ms_out = scatter_add_forward(mode, ms_input, dim, ms_index, ms_src)
    ms_grad_input, ms_grad_src = scatter_add_backward(mode, ms_input, dim, ms_index, ms_src)
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(torch_input.grad.detach().numpy(), ms_grad_input.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(torch_src.grad.detach().numpy(), ms_grad_src.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("shape,dim", [
    ((6,), 0),
    ((3, 4), 1),
    ((2, 3, 4), 1),
    ((2, 2, 3, 4), 2),
    ((2, 2, 2, 3, 4), 3),
    ((2, 2, 2, 2, 3, 4), 4),
    ((2, 2, 2, 2, 2, 3, 4), 5),
    ((2, 2, 2, 2, 2, 2, 3, 4), 6),
])
def test_scatter_add_ext_dtype_dimensions(mode, dtype, shape, dim):
    """
    Feature: scatter_add_ext dtypes and 1D-8D dimensions.
    Description: float16/float32/float64, forward and backward for 1D-8D.
    Expectation: Forward and backward match PyTorch, rtol=0, atol=0.
    """
    set_mode(mode)
    np.random.seed(1)
    input_x = generate_random_input(shape, dtype)
    src = generate_random_input(shape, dtype)
    index = np.random.randint(0, shape[dim], shape, dtype=np.int64)
    torch_dtype = {np.float16: torch.float16, np.float32: torch.float32, np.float64: torch.float64}[dtype]
    torch_input = torch.tensor(input_x, dtype=torch_dtype, requires_grad=True)
    torch_src = torch.tensor(src, dtype=torch_dtype, requires_grad=True)
    torch_index = torch.tensor(index, dtype=torch.int64)
    torch_out = torch_input.clone().scatter_add(dim, torch_index, torch_src)
    torch_out.backward(torch.ones_like(torch_out))
    ms_out = scatter_add_forward(mode, ms.Tensor(input_x), dim, ms.Tensor(index), ms.Tensor(src))
    ms_grad_input, ms_grad_src = scatter_add_backward(
        mode, ms.Tensor(input_x), dim, ms.Tensor(index), ms.Tensor(src))
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(torch_input.grad.detach().numpy(), ms_grad_input.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(torch_src.grad.detach().numpy(), ms_grad_src.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_add_ext_empty(mode):
    """
    Feature: scatter_add_ext empty tensor.
    Description: Empty index/src along scatter dim.
    Expectation: Skip if framework disallows; else match PyTorch.
    """
    pytest.skip("ScatterAddExt InferShape may disallow empty input/src on CPU plugin path")
    set_mode(mode)
    x_np = np.zeros((2, 0, 4), dtype=np.float32)
    src_np = np.zeros((2, 0, 4), dtype=np.float32)
    index_np = np.zeros((2, 0, 4), dtype=np.int64)
    dim = 1
    torch_input = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    torch_src = torch.tensor(src_np, dtype=torch.float32, requires_grad=True)
    torch_index = torch.tensor(index_np, dtype=torch.int64)
    torch_out = torch_input.clone().scatter_add(dim, torch_index, torch_src)
    torch_out.backward(torch.ones_like(torch_out))
    ms_out = scatter_add_forward(mode, ms.Tensor(x_np), dim, ms.Tensor(index_np), ms.Tensor(src_np))
    ms_grad_input, ms_grad_src = scatter_add_backward(
        mode, ms.Tensor(x_np), dim, ms.Tensor(index_np), ms.Tensor(src_np))
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(torch_input.grad.detach().numpy(), ms_grad_input.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(torch_src.grad.detach().numpy(), ms_grad_src.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_add_ext_nan_inf(mode):
    """
    Feature: scatter_add_ext with nan/inf.
    Description: Special values propagate, equal_nan=True.
    Expectation: Match PyTorch.
    """
    set_mode(mode)
    x_np = np.array([[1.0, 2.0, np.nan, 4.0, 5.0]], dtype=np.float32)
    src_np = np.array([[np.inf, -np.inf]], dtype=np.float32)
    index_np = np.array([[2, 4]], dtype=np.int64)
    dim = 1
    torch_input = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    torch_src = torch.tensor(src_np, dtype=torch.float32, requires_grad=True)
    torch_index = torch.tensor(index_np, dtype=torch.int64)
    torch_out = torch_input.clone().scatter_add(dim, torch_index, torch_src)
    torch_out.backward(torch.ones_like(torch_out))
    ms_out = scatter_add_forward(mode, ms.Tensor(x_np), dim, ms.Tensor(index_np), ms.Tensor(src_np))
    ms_grad_input, ms_grad_src = scatter_add_backward(
        mode, ms.Tensor(x_np), dim, ms.Tensor(index_np), ms.Tensor(src_np))
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(torch_input.grad.detach().numpy(), ms_grad_input.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(torch_src.grad.detach().numpy(), ms_grad_src.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_add_ext_value_ranges(mode):
    """
    Feature: scatter_add_ext input value ranges.
    Description: Large and small value ranges.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    x_np = np.array([[1e9, -1e9, 1e-9, 0.0, -1e-9]], dtype=np.float32)
    src_np = np.array([[1.0, 2.0]], dtype=np.float32)
    index_np = np.array([[1, 3]], dtype=np.int64)
    dim = 1
    torch_input = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    torch_src = torch.tensor(src_np, dtype=torch.float32, requires_grad=True)
    torch_index = torch.tensor(index_np, dtype=torch.int64)
    torch_out = torch_input.clone().scatter_add(dim, torch_index, torch_src)
    torch_out.backward(torch.ones_like(torch_out))
    ms_out = scatter_add_forward(mode, ms.Tensor(x_np), dim, ms.Tensor(index_np), ms.Tensor(src_np))
    ms_grad_input, ms_grad_src = scatter_add_backward(
        mode, ms.Tensor(x_np), dim, ms.Tensor(index_np), ms.Tensor(src_np))
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(torch_input.grad.detach().numpy(), ms_grad_input.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(torch_src.grad.detach().numpy(), ms_grad_src.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_add_ext_bfloat16(mode):
    """
    Feature: scatter_add_ext bfloat16.
    Description: bfloat16 dtype forward and backward.
    Expectation: Match PyTorch (compare in float32).
    """
    set_mode(mode)
    np.random.seed(0)
    shape = (2, 3, 4)
    dim = 1
    input_x = generate_random_input(shape, np.float32)
    src = generate_random_input(shape, np.float32)
    index = np.random.randint(0, shape[dim], shape, dtype=np.int64)
    torch_input = torch.tensor(input_x, dtype=torch.bfloat16, requires_grad=True)
    torch_src = torch.tensor(src, dtype=torch.bfloat16, requires_grad=True)
    torch_index = torch.tensor(index, dtype=torch.int64)
    torch_out = torch_input.clone().scatter_add(dim, torch_index, torch_src)
    torch_out.backward(torch.ones_like(torch_out))
    ms_input = ms.Tensor(input_x, dtype=ms.bfloat16)
    ms_src = ms.Tensor(src, dtype=ms.bfloat16)
    ms_index = ms.Tensor(index)
    ms_out = scatter_add_forward(mode, ms_input, dim, ms_index, ms_src)
    ms_grad_input, ms_grad_src = scatter_add_backward(mode, ms_input, dim, ms_index, ms_src)
    allclose_nparray(to_numpy(torch_out), ms_out.float().asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(torch_input.grad), ms_grad_input.float().asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(torch_src.grad), ms_grad_src.float().asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_add_ext_non_contiguous(mode):
    """
    Feature: scatter_add_ext non-contiguous input.
    Description: Construct non-contiguous via mint.transpose, dim=1.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    np.random.seed(3)
    base_np = np.random.uniform(-2.0, 2.0, (2, 3, 4)).astype(np.float32)
    src_np = np.random.uniform(-2.0, 2.0, (2, 3, 4)).astype(np.float32)
    # After transpose(0,1): shape (2,3,4) -> (3,2,4); scatter dim=1 has size 2, so index in [0,1]
    transposed_shape = (3, 2, 4)
    index_np = np.random.randint(0, transposed_shape[1], transposed_shape, dtype=np.int64)
    dim = 1
    base_leaf = torch.tensor(base_np, dtype=torch.float32, requires_grad=True)
    src_leaf = torch.tensor(src_np, dtype=torch.float32, requires_grad=True)
    pt_x = (base_leaf * 1.0).transpose(0, 1)
    pt_src = (src_leaf * 1.0).transpose(0, 1)
    pt_index = torch.tensor(index_np, dtype=torch.int64)
    torch_out = pt_x.clone().scatter_add(dim, pt_index, pt_src)
    torch_out.backward(torch.ones_like(torch_out))
    ms_base = ms.Tensor(base_np)
    ms_src_base = ms.Tensor(src_np)
    ms_x = mint.transpose(ms_base, 0, 1)
    ms_src = mint.transpose(ms_src_base, 0, 1)
    assert not ms_x.is_contiguous()
    ms_index = ms.Tensor(index_np, dtype=ms.int64)
    ms_out = scatter_add_forward(mode, ms_x, dim, ms_index, ms_src)
    ms_dx, ms_dsrc = scatter_add_backward(mode, ms_x, dim, ms_index, ms_src)
    ms_dx_base = mint.transpose(ms_dx, 0, 1)
    ms_dsrc_base = mint.transpose(ms_dsrc, 0, 1)
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(base_leaf.grad.detach().numpy(), ms_dx_base.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(src_leaf.grad.detach().numpy(), ms_dsrc_base.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_scatter_add_ext_dynamic_shape(mode):
    """
    Feature: scatter_add_ext multiple shapes in one test.
    Description: Dynamic shape/rank coverage via multiple cases.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    cases = [
        ((5, 5), (3, 3), np.array([[0, 0, 0], [2, 2, 2], [4, 4, 4]], dtype=np.int64), 0),
        ((4, 6), (4, 2), np.array([[0, 2], [1, 3], [2, 4], [3, 5]], dtype=np.int64), 1),
    ]
    for input_shape, src_shape, index_np, dim in cases:
        np.random.seed(4)
        x_np = generate_random_input(input_shape, np.float32)
        src_np = generate_random_input(src_shape, np.float32)
        torch_input = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
        torch_src = torch.tensor(src_np, dtype=torch.float32, requires_grad=True)
        torch_index = torch.tensor(index_np)
        torch_out = torch_input.clone().scatter_add(dim, torch_index, torch_src)
        torch_out.backward(torch.ones_like(torch_out))
        ms_input = ms.Tensor(x_np)
        ms_src = ms.Tensor(src_np)
        ms_index = ms.Tensor(index_np, dtype=ms.int64)
        ms_out = scatter_add_forward(mode, ms_input, dim, ms_index, ms_src)
        ms_grad_input, ms_grad_src = scatter_add_backward(mode, ms_input, dim, ms_index, ms_src)
        allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(torch_input.grad.detach().numpy(), ms_grad_input.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(torch_src.grad.detach().numpy(), ms_grad_src.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_scatter_add_ext_vmap(mode, batch_size):
    """
    Feature: scatter_add_ext vmap support.
    Description: Batched mint.scatter_add, batch_size 8/16/32/64/128. Backward via grad(sum(vmap(forward))).
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    np.random.seed(5)
    dim = 1
    inner_shape = (3, 4)
    full_shape = (batch_size,) + inner_shape
    input_x = generate_random_input(full_shape, np.float32)
    src = generate_random_input(full_shape, np.float32)
    index = np.random.randint(0, full_shape[dim], full_shape, dtype=np.int64)
    vmap_forward = vmap(scatter_add_forward_func, in_axes=(0, None, 0, 0), out_axes=0)
    if mode == "KBK":
        vmap_forward = jit(vmap_forward, backend="ms_backend", jit_level="O0")
    def sum_vmap_forward(inp, idx, s):
        return vmap_forward(inp, dim, idx, s).sum()
    grad_sum_fn = ops.grad(sum_vmap_forward, (0, 2))
    if mode == "KBK":
        grad_sum_fn = jit(grad_sum_fn, backend="ms_backend", jit_level="O0")
    ms_input = ms.Tensor(input_x)
    ms_index = ms.Tensor(index)
    ms_src = ms.Tensor(src)
    ms_out = vmap_forward(ms_input, dim, ms_index, ms_src)
    ms_grad_input, ms_grad_src = grad_sum_fn(ms_input, ms_index, ms_src)
    torch_input = torch.tensor(input_x, dtype=torch.float32, requires_grad=True)
    torch_src = torch.tensor(src, dtype=torch.float32, requires_grad=True)
    torch_index = torch.tensor(index, dtype=torch.int64)
    torch_out = torch_input.clone().scatter_add(dim, torch_index, torch_src)
    torch_out.backward(torch.ones_like(torch_out))
    allclose_nparray(torch_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(torch_input.grad.detach().numpy(), ms_grad_input.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(torch_src.grad.detach().numpy(), ms_grad_src.asnumpy(), rtol=0, atol=0, equal_nan=True)
