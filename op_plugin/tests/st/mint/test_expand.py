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
"""Tensor.expand(size) op test case."""

import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import mint, ops, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    return np.random.uniform(-10, 10, shape).astype(dtype)


def _ms_expand_impl(x, shape):
    size = ms.Tensor(np.array(shape), ms.int32)
    return x.expand(size)


def expand_forward_func(x, shape):
    return _ms_expand_impl(x, shape)


def expand_backward_func(x, shape):
    grad_fn = ops.grad(_ms_expand_impl, (0,))
    return grad_fn(x, shape)


KBK_EXPAND_FORWARD = jit(expand_forward_func, backend="ms_backend", jit_level="O0")
KBK_EXPAND_BACKWARD = jit(expand_backward_func, backend="ms_backend", jit_level="O0")


def expand_forward(mode, x, shape):
    if mode == "pynative":
        return expand_forward_func(x, shape)
    return KBK_EXPAND_FORWARD(x, shape)


def expand_backward(mode, x, shape):
    if mode == "pynative":
        return expand_backward_func(x, shape)
    return KBK_EXPAND_BACKWARD(x, shape)


def set_mode(mode):
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def to_numpy(t):
    if t.dtype == torch.bfloat16:
        return t.detach().to(torch.float32).cpu().numpy()
    return t.detach().cpu().numpy()


def expect_forward(x, shape):
    return x.expand(*shape)


def expect_backward(x, shape, grad_out):
    x = x.clone().requires_grad_(True)
    out = x.expand(*shape)
    out.backward(grad_out)
    return x.grad


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_expand_default(mode):
    """
    Feature: Test Tensor.expand with default usage.
    Description: Tensor.expand(size) forward and backward.
    Expectation: Match PyTorch tensor.expand with rtol=0, atol=0.
    """
    set_mode(mode)
    x_np = generate_random_input((2, 1, 4), np.float32)
    shape = (2, 3, 4)
    pt_x = torch.tensor(x_np)
    expect = expect_forward(pt_x, shape)
    grad_out = torch.ones_like(expect)
    expect_grad = expect_backward(pt_x, shape, grad_out)
    ms_x = ms.Tensor(x_np)
    out = expand_forward(mode, ms_x, shape)
    gx = expand_backward(mode, ms_x, shape)
    allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("input_shape, target_shape", [
    ((), (3,)),
    ((5,), (5,)),
    ((1,), (5,)),
    ((2, 3), (2, 3)),
    ((1, 3), (2, 3)),
    ((2, 3, 4), (2, 3, 4)),
    ((2, 1, 4), (2, 3, 4)),
    ((2, 2, 3, 4), (2, 2, 3, 4)),
    ((1, 2, 1, 4), (2, 2, 3, 4)),
    ((2, 2, 2, 3, 4), (2, 2, 2, 3, 4)),
    ((1, 2, 2, 2, 3, 4), (2, 2, 2, 2, 3, 4)),
    ((2, 1, 2, 2, 2, 3, 4), (2, 2, 2, 2, 2, 3, 4)),
    ((2, 1, 2, 1, 2, 2, 3, 4), (2, 2, 2, 2, 2, 2, 3, 4)),
])
def test_expand_dimensions(mode, input_shape, target_shape):
    """
    Feature: Test Tensor.expand on various shapes.
    Description: Various input and target shapes.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    x_np = generate_random_input(input_shape, np.float32)
    pt_x = torch.tensor(x_np)
    expect = expect_forward(pt_x, target_shape)
    grad_out = torch.ones_like(expect)
    expect_grad = expect_backward(pt_x, target_shape, grad_out)
    out = expand_forward(mode, ms.Tensor(x_np), target_shape)
    gx = expand_backward(mode, ms.Tensor(x_np), target_shape)
    allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_expand_dtype(mode, dtype):
    """
    Feature: Test Tensor.expand with float16 and float32.
    Description: dtype coverage.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    x_np = generate_random_input((3, 1), dtype)
    shape = (3, 4)
    pt_x = torch.tensor(x_np)
    expect = expect_forward(pt_x, shape)
    grad_out = torch.ones_like(expect)
    expect_grad = expect_backward(pt_x, shape, grad_out)
    out = expand_forward(mode, ms.Tensor(x_np), shape)
    gx = expand_backward(mode, ms.Tensor(x_np), shape)
    allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_expand_bfloat16(mode):
    """
    Feature: Test Tensor.expand with bfloat16.
    Description: bfloat16 dtype.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    x_np = generate_random_input((2, 1, 4), np.float32)
    shape = (2, 3, 4)
    pt_x = torch.tensor(x_np, dtype=torch.bfloat16)
    expect = expect_forward(pt_x, shape)
    grad_out = torch.ones_like(expect)
    expect_grad = expect_backward(pt_x, shape, grad_out)
    ms_x = ms.Tensor(x_np, dtype=ms.bfloat16)
    out = expand_forward(mode, ms_x, shape)
    gx = expand_backward(mode, ms_x, shape)
    allclose_nparray(to_numpy(expect), out.float().asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), gx.float().asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_expand_empty(mode):
    """
    Feature: Test Tensor.expand with empty tensor.
    Description: Empty shape (1, 1, 0, 4) expand to (2, 3, 0, 4).
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    x_np = generate_random_input((1, 1, 0, 4), np.float32)
    shape = (2, 3, 0, 4)
    pt_x = torch.tensor(x_np)
    expect = expect_forward(pt_x, shape)
    grad_out = torch.ones_like(expect)
    expect_grad = expect_backward(pt_x, shape, grad_out)
    out = expand_forward(mode, ms.Tensor(x_np), shape)
    gx = expand_backward(mode, ms.Tensor(x_np), shape)
    allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_expand_dynamic_shape_rank_and_attr_cast(mode):
    """
    Feature: Test Tensor.expand with multiple shapes in one test.
    Description: Dynamic shape/rank coverage.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    cases = [((2, 3), (2, 3)), ((1, 4), (3, 4)), ((2, 1, 1), (2, 3, 4))]
    for input_shape, target_shape in cases:
        x_np = generate_random_input(input_shape, np.float32)
        pt_x = torch.tensor(x_np)
        expect = expect_forward(pt_x, target_shape)
        grad_out = torch.ones_like(expect)
        expect_grad = expect_backward(pt_x, target_shape, grad_out)
        out = expand_forward(mode, ms.Tensor(x_np), target_shape)
        gx = expand_backward(mode, ms.Tensor(x_np), target_shape)
        allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(to_numpy(expect_grad), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_expand_value_ranges(mode):
    """
    Feature: Test Tensor.expand with large and small value ranges.
    Description: Validate input value ranges.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    x_np = np.array([[1e9, -1e9, 1e-9]], dtype=np.float32)
    shape = (2, 3)
    pt_x = torch.tensor(x_np)
    expect = expect_forward(pt_x, shape)
    grad_out = torch.ones_like(expect)
    expect_grad = expect_backward(pt_x, shape, grad_out)
    out = expand_forward(mode, ms.Tensor(x_np), shape)
    gx = expand_backward(mode, ms.Tensor(x_np), shape)
    allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_expand_non_contiguous(mode):
    """
    Feature: Test Tensor.expand with non-contiguous input.
    Description: Construct with mint.transpose, forward and backward.
    Expectation: Match PyTorch.
    """
    set_mode(mode)
    base_shape = (4, 3, 2)
    x_np = generate_random_input(base_shape, np.float32)
    shape = (4, 3, 4, 2)
    pt_x_base = torch.tensor(x_np)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    expect = expect_forward(pt_x, shape)
    grad_out = torch.ones_like(expect)
    expect_grad = expect_backward(pt_x, shape, grad_out)
    ms_x_base = ms.Tensor(x_np)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()
    out = expand_forward(mode, ms_x, shape)
    gx = expand_backward(mode, ms_x, shape)
    allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_expand_nan_inf(mode):
    """
    Feature: Test Tensor.expand with nan and inf in input.
    Description: Special values propagate correctly.
    Expectation: Match PyTorch with equal_nan=True.
    """
    set_mode(mode)
    x_np = np.array([[1.0, np.nan, np.inf]], dtype=np.float32)
    shape = (2, 3)
    pt_x = torch.tensor(x_np)
    expect = expect_forward(pt_x, shape)
    grad_out = torch.ones_like(expect)
    expect_grad = expect_backward(pt_x, shape, grad_out)
    out = expand_forward(mode, ms.Tensor(x_np), shape)
    gx = expand_backward(mode, ms.Tensor(x_np), shape)
    allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_grad), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_expand_vmap(mode, batch_size):
    """
    Feature: Test Tensor.expand with vmap.
    Description: Batched expand, batch_size 8/16/32/64/128.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    input_shape = (batch_size, 2, 1)
    target_shape = (batch_size, 2, 4)
    x_np = generate_random_input(input_shape, np.float32)
    def single_forward(x, s):
        return _ms_expand_impl(x, s)
    single_backward = ops.grad(single_forward, (0,))
    vmap_forward = vmap(single_forward, in_axes=(0, None), out_axes=0)
    vmap_backward = vmap(single_backward, in_axes=(0, None), out_axes=0)
    if mode == "KBK":
        vmap_forward = jit(vmap_forward, backend="ms_backend", jit_level="O0")
        vmap_backward = jit(vmap_backward, backend="ms_backend", jit_level="O0")
    inner_shape = (2, 4)
    ms_x = ms.Tensor(x_np)
    out = vmap_forward(ms_x, inner_shape)
    gx = vmap_backward(ms_x, inner_shape)
    pt_x = torch.tensor(x_np, requires_grad=True)
    expect = pt_x.expand(*target_shape)
    expect.sum().backward()
    allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(pt_x.grad), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)
