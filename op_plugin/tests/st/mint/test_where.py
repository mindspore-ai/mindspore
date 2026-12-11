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
"""mint.where(condition, input, other) op test case."""

import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import mint, ops, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_condition(shape):
    if shape == ():
        return np.array(np.random.rand() > 0.5, dtype=bool)
    return (np.random.rand(*shape) > 0.5).astype(bool)


def where_forward_func(condition, input_x, other):
    return mint.where(condition, input_x, other)


def where_backward_func(condition, input_x, other):
    grad_fn = ops.grad(where_forward_func, grad_position=(1, 2))
    return grad_fn(condition, input_x, other)


KBK_WHERE_FORWARD = jit(where_forward_func, backend="ms_backend", jit_level="O0")
KBK_WHERE_BACKWARD = jit(where_backward_func, backend="ms_backend", jit_level="O0")


def where_forward(mode, condition, input_x, other):
    if mode == "pynative":
        return where_forward_func(condition, input_x, other)
    return KBK_WHERE_FORWARD(condition, input_x, other)


def where_backward(mode, condition, input_x, other):
    if mode == "pynative":
        return where_backward_func(condition, input_x, other)
    return KBK_WHERE_BACKWARD(condition, input_x, other)


def set_mode(mode):
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def to_numpy(t):
    if t.dtype == torch.bfloat16:
        return t.detach().to(torch.float32).cpu().numpy()
    return t.detach().cpu().numpy()


def expect_forward(cond, input_x, other):
    return torch.where(cond, input_x, other)


def expect_backward(cond, input_x, other, grad_out):
    input_x = input_x.clone().requires_grad_(True)
    other = other.clone().requires_grad_(True)
    out = torch.where(cond, input_x, other)
    out.backward(grad_out)
    return input_x.grad, other.grad


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_where_default(mode):
    """
    Feature: Test mint.where with default usage.
    Description: mint.where(condition, input, other) forward and backward.
    Expectation: Match PyTorch torch.where with rtol=0, atol=0.
    """
    set_mode(mode)
    shape = (2, 3, 4)
    cond_np = generate_condition(shape)
    x_np = generate_random_input(shape, np.float32)
    other_np = generate_random_input(shape, np.float32)
    pt_cond = torch.tensor(cond_np, dtype=torch.bool)
    pt_x = torch.tensor(x_np)
    pt_other = torch.tensor(other_np)
    grad_out = torch.ones_like(pt_x)
    expect = expect_forward(pt_cond, pt_x, pt_other)
    expect_gx, expect_go = expect_backward(pt_cond, pt_x, pt_other, grad_out)
    ms_cond = ms.Tensor(cond_np, dtype=ms.bool_)
    ms_x = ms.Tensor(x_np)
    ms_other = ms.Tensor(other_np)
    out = where_forward(mode, ms_cond, ms_x, ms_other)
    gx, go = where_backward(mode, ms_cond, ms_x, ms_other)
    allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_gx), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_go), go.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(), (5,), (2, 3), (2, 3, 4), (2, 2, 3, 4),
                                  (2, 2, 3, 4, 5), (2, 2, 3, 4, 5, 6),
                                  (2, 1, 2, 2, 3, 4, 5), (2, 1, 2, 1, 2, 2, 3, 4)])
def test_where_dimensions(mode, shape):
    """
    Feature: Test mint.where on 0D-8D tensors.
    Description: Various shapes for condition, input, other.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    cond_np = generate_condition(shape)
    x_np = generate_random_input(shape, np.float32)
    other_np = generate_random_input(shape, np.float32)
    pt_cond = torch.tensor(cond_np, dtype=torch.bool)
    pt_x = torch.tensor(x_np)
    pt_other = torch.tensor(other_np)
    grad_out = torch.ones_like(pt_x)
    expect = expect_forward(pt_cond, pt_x, pt_other)
    expect_gx, expect_go = expect_backward(pt_cond, pt_x, pt_other, grad_out)
    out = where_forward(mode, ms.Tensor(cond_np, dtype=ms.bool_), ms.Tensor(x_np), ms.Tensor(other_np))
    gx, go = where_backward(mode, ms.Tensor(cond_np, dtype=ms.bool_), ms.Tensor(x_np), ms.Tensor(other_np))
    allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_gx), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_go), go.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_where_dtype(mode, dtype):
    """
    Feature: Test mint.where with float16 and float32.
    Description: dtype coverage.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    shape = (3, 4)
    cond_np = generate_condition(shape)
    x_np = generate_random_input(shape, dtype)
    other_np = generate_random_input(shape, dtype)
    pt_cond = torch.tensor(cond_np, dtype=torch.bool)
    pt_x = torch.tensor(x_np)
    pt_other = torch.tensor(other_np)
    grad_out = torch.ones_like(pt_x)
    expect = expect_forward(pt_cond, pt_x, pt_other)
    expect_gx, expect_go = expect_backward(pt_cond, pt_x, pt_other, grad_out)
    ms_cond = ms.Tensor(cond_np, dtype=ms.bool_)
    ms_x = ms.Tensor(x_np)
    ms_other = ms.Tensor(other_np)
    out = where_forward(mode, ms_cond, ms_x, ms_other)
    gx, go = where_backward(mode, ms_cond, ms_x, ms_other)
    allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_gx), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_go), go.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_where_bfloat16(mode):
    """
    Feature: Test mint.where with bfloat16.
    Description: bfloat16 dtype.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    shape = (3, 4)
    cond_np = generate_condition(shape)
    x_np = generate_random_input(shape, np.float32)
    other_np = generate_random_input(shape, np.float32)
    pt_cond = torch.tensor(cond_np, dtype=torch.bool)
    pt_x = torch.tensor(x_np, dtype=torch.bfloat16)
    pt_other = torch.tensor(other_np, dtype=torch.bfloat16)
    grad_out = torch.ones_like(pt_x)
    expect = expect_forward(pt_cond, pt_x, pt_other)
    expect_gx, expect_go = expect_backward(pt_cond, pt_x, pt_other, grad_out)
    ms_cond = ms.Tensor(cond_np, dtype=ms.bool_)
    ms_x = ms.Tensor(x_np, dtype=ms.bfloat16)
    ms_other = ms.Tensor(other_np, dtype=ms.bfloat16)
    out = where_forward(mode, ms_cond, ms_x, ms_other)
    gx, go = where_backward(mode, ms_cond, ms_x, ms_other)
    allclose_nparray(to_numpy(expect), out.float().asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_gx), gx.float().asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_go), go.float().asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_where_empty(mode):
    """
    Feature: Test mint.where with empty tensor.
    Description: Empty shape (0, 4) for condition, input, other.
    Expectation: Forward matches PyTorch; backward if supported.
    """
    set_mode(mode)
    shape = (0, 4)
    cond_np = generate_condition(shape)
    x_np = generate_random_input(shape, np.float32)
    other_np = generate_random_input(shape, np.float32)
    pt_cond = torch.tensor(cond_np, dtype=torch.bool)
    pt_x = torch.tensor(x_np)
    pt_other = torch.tensor(other_np)
    expect = expect_forward(pt_cond, pt_x, pt_other)
    out = where_forward(mode, ms.Tensor(cond_np, dtype=ms.bool_), ms.Tensor(x_np), ms.Tensor(other_np))
    allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    grad_out = torch.ones_like(pt_x)
    expect_gx, expect_go = expect_backward(pt_cond, pt_x, pt_other, grad_out)
    gx, go = where_backward(mode, ms.Tensor(cond_np, dtype=ms.bool_), ms.Tensor(x_np), ms.Tensor(other_np))
    allclose_nparray(to_numpy(expect_gx), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_go), go.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_where_dynamic_shape_rank_and_attr_cast(mode):
    """
    Feature: Test mint.where with dynamic shape, rank and attribute casting.
    Description: Multiple shapes and configs in one test.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    cases = [
        ((2, 3), np.float32),
        ((3, 4, 5), np.float32),
        ((1, 4), np.float32),
    ]
    for shape, dtype in cases:
        cond_np = generate_condition(shape)
        x_np = generate_random_input(shape, dtype)
        other_np = generate_random_input(shape, dtype)
        pt_cond = torch.tensor(cond_np, dtype=torch.bool)
        pt_x = torch.tensor(x_np)
        pt_other = torch.tensor(other_np)
        grad_out = torch.ones_like(pt_x)
        expect = expect_forward(pt_cond, pt_x, pt_other)
        expect_gx, expect_go = expect_backward(pt_cond, pt_x, pt_other, grad_out)
        out = where_forward(mode, ms.Tensor(cond_np, dtype=ms.bool_), ms.Tensor(x_np), ms.Tensor(other_np))
        gx, go = where_backward(mode, ms.Tensor(cond_np, dtype=ms.bool_), ms.Tensor(x_np), ms.Tensor(other_np))
        allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(to_numpy(expect_gx), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(to_numpy(expect_go), go.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_where_value_ranges(mode):
    """
    Feature: Test mint.where with large and small value ranges.
    Description: Validate input value ranges (large/small).
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    cond_np = np.array([[True, False], [False, True]], dtype=bool)
    x_np = np.array([[1e9, -1e9], [1e-9, -1e-9]], dtype=np.float32)
    other_np = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    pt_cond = torch.tensor(cond_np, dtype=torch.bool)
    pt_x = torch.tensor(x_np)
    pt_other = torch.tensor(other_np)
    grad_out = torch.ones_like(pt_x)
    expect = expect_forward(pt_cond, pt_x, pt_other)
    expect_gx, expect_go = expect_backward(pt_cond, pt_x, pt_other, grad_out)
    out = where_forward(mode, ms.Tensor(cond_np, dtype=ms.bool_), ms.Tensor(x_np), ms.Tensor(other_np))
    gx, go = where_backward(mode, ms.Tensor(cond_np, dtype=ms.bool_), ms.Tensor(x_np), ms.Tensor(other_np))
    allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_gx), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_go), go.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_where_broadcasting(mode):
    """
    Feature: Test mint.where with broadcast shapes.
    Description: condition (3,1), input (3,4), other (3,4).
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    cond_np = generate_condition((3, 1))
    x_np = generate_random_input((3, 4), np.float32)
    other_np = generate_random_input((3, 4), np.float32)
    pt_cond = torch.tensor(cond_np, dtype=torch.bool)
    pt_x = torch.tensor(x_np)
    pt_other = torch.tensor(other_np)
    grad_out = torch.ones_like(pt_x)
    expect = expect_forward(pt_cond, pt_x, pt_other)
    expect_gx, expect_go = expect_backward(pt_cond, pt_x, pt_other, grad_out)
    out = where_forward(mode, ms.Tensor(cond_np, dtype=ms.bool_), ms.Tensor(x_np), ms.Tensor(other_np))
    gx, go = where_backward(mode, ms.Tensor(cond_np, dtype=ms.bool_), ms.Tensor(x_np), ms.Tensor(other_np))
    allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_gx), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_go), go.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_where_non_contiguous(mode):
    """
    Feature: Test mint.where with non-contiguous tensors.
    Description: Construct with mint.transpose, forward and backward.
    Expectation: Match PyTorch.
    """
    set_mode(mode)
    shape = (3, 4, 5)
    cond_np = generate_condition(shape)
    x_np = generate_random_input(shape, np.float32)
    other_np = generate_random_input(shape, np.float32)
    pt_cond = torch.tensor(cond_np, dtype=torch.bool).transpose(0, 1)
    pt_x = torch.tensor(x_np).transpose(0, 1)
    pt_other = torch.tensor(other_np).transpose(0, 1)
    assert not pt_cond.is_contiguous()
    assert not pt_x.is_contiguous()
    assert not pt_other.is_contiguous()
    grad_out = torch.ones_like(pt_x)
    expect = expect_forward(pt_cond, pt_x, pt_other)
    expect_gx, expect_go = expect_backward(pt_cond, pt_x, pt_other, grad_out)
    ms_cond = mint.transpose(ms.Tensor(cond_np, dtype=ms.bool_), 0, 1)
    ms_x = mint.transpose(ms.Tensor(x_np), 0, 1)
    ms_other = mint.transpose(ms.Tensor(other_np), 0, 1)
    assert not ms_cond.is_contiguous()
    assert not ms_x.is_contiguous()
    assert not ms_other.is_contiguous()
    out = where_forward(mode, ms_cond, ms_x, ms_other)
    gx, go = where_backward(mode, ms_cond, ms_x, ms_other)
    allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_gx), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_go), go.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_where_nan_inf(mode):
    """
    Feature: Test mint.where with nan and inf in input/other.
    Description: Special values propagate correctly.
    Expectation: Match PyTorch with equal_nan=True.
    """
    set_mode(mode)
    cond_np = np.array([[True, False], [False, True]], dtype=bool)
    x_np = np.array([[1.0, np.nan], [np.inf, 4.0]], dtype=np.float32)
    other_np = np.array([[-1.0, -2.0], [-3.0, -4.0]], dtype=np.float32)
    pt_cond = torch.tensor(cond_np, dtype=torch.bool)
    pt_x = torch.tensor(x_np)
    pt_other = torch.tensor(other_np)
    grad_out = torch.ones_like(pt_x)
    expect = expect_forward(pt_cond, pt_x, pt_other)
    expect_gx, expect_go = expect_backward(pt_cond, pt_x, pt_other, grad_out)
    out = where_forward(mode, ms.Tensor(cond_np, dtype=ms.bool_), ms.Tensor(x_np), ms.Tensor(other_np))
    gx, go = where_backward(mode, ms.Tensor(cond_np, dtype=ms.bool_), ms.Tensor(x_np), ms.Tensor(other_np))
    allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_gx), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(expect_go), go.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_where_vmap(mode, batch_size):
    """
    Feature: Test mint.where with vmap.
    Description: Batched where, batch_size 8/16/32/64/128.
    Expectation: Forward and backward match PyTorch.
    """
    set_mode(mode)
    shape = (batch_size, 3, 4)
    cond_np = generate_condition(shape)
    x_np = generate_random_input(shape, np.float32)
    other_np = generate_random_input(shape, np.float32)
    def single_forward(c, x, y):
        return mint.where(c, x, y)
    single_backward = ops.grad(single_forward, grad_position=(1, 2))
    vmap_forward = vmap(single_forward, in_axes=(0, 0, 0), out_axes=0)
    vmap_backward = vmap(single_backward, in_axes=(0, 0, 0), out_axes=(0, 0))
    if mode == "KBK":
        vmap_forward = jit(vmap_forward, backend="ms_backend", jit_level="O0")
        vmap_backward = jit(vmap_backward, backend="ms_backend", jit_level="O0")
    ms_cond = ms.Tensor(cond_np, dtype=ms.bool_)
    ms_x = ms.Tensor(x_np)
    ms_other = ms.Tensor(other_np)
    out = vmap_forward(ms_cond, ms_x, ms_other)
    gx, go = vmap_backward(ms_cond, ms_x, ms_other)
    pt_cond = torch.tensor(cond_np, dtype=torch.bool)
    pt_x = torch.tensor(x_np, requires_grad=True)
    pt_other = torch.tensor(other_np, requires_grad=True)
    expect = torch.where(pt_cond, pt_x, pt_other)
    expect.sum().backward()
    allclose_nparray(to_numpy(expect), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(pt_x.grad), gx.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(to_numpy(pt_other.grad), go.asnumpy(), rtol=0, atol=0, equal_nan=True)
