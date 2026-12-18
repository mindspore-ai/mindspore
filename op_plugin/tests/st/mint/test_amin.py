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
"""amin op test case (mint.amin vs torch.amin)"""
# pylint: disable=unused-variable

import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import context, jit, mint, ops, vmap

from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def _set_mode(mode):
    ms.set_device("CPU")
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_random_input(shape, dtype):
    """Generate random input data based on dtype."""
    if dtype == np.bool_:
        return np.random.choice([True, False], size=shape)
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-5, 6, size=shape).astype(dtype)
    return np.random.uniform(-1, 1, size=shape).astype(dtype)


def generate_expect_forward_output(x, dim=None, keepdim=False):
    """Generate expected forward output using PyTorch."""
    if dim is None:
        return torch.amin(x)
    return torch.amin(x, dim=dim, keepdim=keepdim)


def generate_expect_backward_output(x, dim=None, keepdim=False):
    """Generate expected backward output using PyTorch autograd."""
    x = x.detach().clone().requires_grad_(True)
    out = generate_expect_forward_output(x, dim=dim, keepdim=keepdim)
    out.backward(torch.ones_like(out))
    return x.grad


def amin_forward_func(x, dim=None, keepdim=False):
    """MindSpore amin forward wrapper."""
    if dim is None:
        return mint.amin(x)
    return mint.amin(x, dim=dim, keepdim=keepdim)


def amin_backward_func(x, dim=None, keepdim=False):
    """MindSpore amin backward wrapper."""
    def forward(inp):
        return amin_forward_func(inp, dim=dim, keepdim=keepdim)
    return ops.grad(forward, (0,))(x)


KBK_AMIN_FORWARD = jit(amin_forward_func, backend="ms_backend", jit_level="O0")
KBK_AMIN_BACKWARD = jit(amin_backward_func, backend="ms_backend", jit_level="O0")


def amin_forward(mode, x, dim=None, keepdim=False):
    """Run amin forward under pynative/KBK mode."""
    if mode == "pynative":
        return amin_forward_func(x, dim=dim, keepdim=keepdim)
    return KBK_AMIN_FORWARD(x, dim=dim, keepdim=keepdim)


def amin_backward(mode, x, dim=None, keepdim=False):
    """Run amin backward under pynative/KBK mode."""
    if mode == "pynative":
        return amin_backward_func(x, dim=dim, keepdim=keepdim)
    return KBK_AMIN_BACKWARD(x, dim=dim, keepdim=keepdim)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_amin_std(mode):
    """
    Feature: standard forward/backward.
    Description: compare mint.amin with torch.amin on typical float input.
    Expectation: forward and backward results match torch.
    """
    _set_mode(mode)
    x_np = generate_random_input((3, 4, 5), np.float32)
    dim = 1
    keepdim = False

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, dim=dim, keepdim=keepdim)
    expect_grad = generate_expect_backward_output(torch_x, dim=dim, keepdim=keepdim)

    ms_x = ms.Tensor(x_np)
    out = amin_forward(mode, ms_x, dim=dim, keepdim=keepdim)
    out_grad = amin_backward(mode, ms_x, dim=dim, keepdim=keepdim)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), out_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dim", [None, 0, 1, 2, -1, (0, 2), [-1]])
@pytest.mark.parametrize("keepdim", [True, False])
def test_amin_params(mode, dim, keepdim):
    """
    Feature: dim/keepdim coverage.
    Description: compare mint.amin with torch.amin across different dims.
    Expectation: forward and backward results match torch.
    """
    _set_mode(mode)
    x_np = generate_random_input((3, 4, 5), np.float32)
    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, dim=dim, keepdim=keepdim)
    expect_grad = generate_expect_backward_output(torch_x, dim=dim, keepdim=keepdim)

    ms_x = ms.Tensor(x_np)
    out = amin_forward(mode, ms_x, dim=dim, keepdim=keepdim)
    out_grad = amin_backward(mode, ms_x, dim=dim, keepdim=keepdim)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), out_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_amin_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage.
    Description: compare mint.amin with torch.amin across float dtypes.
    Expectation: forward and backward results match torch.
    """
    _set_mode(mode)
    x_np = generate_random_input((2, 3, 4), dtype)
    torch_dtype = getattr(torch, dtype.__name__)

    torch_x = torch.tensor(x_np, dtype=torch_dtype)
    expect = generate_expect_forward_output(torch_x, dim=1, keepdim=False)
    expect_grad = generate_expect_backward_output(torch_x, dim=1, keepdim=False)

    ms_x = ms.Tensor(x_np)
    out = amin_forward(mode, ms_x, dim=1, keepdim=False)
    out_grad = amin_backward(mode, ms_x, dim=1, keepdim=False)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), out_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_amin_empty_tensor(mode):
    """
    Feature: empty tensor support.
    Description: empty tensor with reduction dim not-empty should produce empty output.
    Expectation: forward and backward results match torch.
    """
    _set_mode(mode)
    x_np = np.empty((0, 3, 4), dtype=np.float32)
    dim = 2  # reduce over non-empty axis
    keepdim = False

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, dim=dim, keepdim=keepdim)
    expect_grad = generate_expect_backward_output(torch_x, dim=dim, keepdim=keepdim)

    ms_x = ms.Tensor(x_np)
    out = amin_forward(mode, ms_x, dim=dim, keepdim=keepdim)
    out_grad = amin_backward(mode, ms_x, dim=dim, keepdim=keepdim)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), out_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_amin_inf_nan(mode):
    """
    Feature: inf/nan handling.
    Description: amin should match torch behavior with inf/nan values.
    Expectation: forward and backward results match torch.
    """
    _set_mode(mode)
    x_np = np.array([1.0, np.inf, -np.inf, np.nan, 2.0], dtype=np.float32)
    dim = 0
    keepdim = False

    torch_x = torch.tensor(x_np, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, dim=dim, keepdim=keepdim)
    expect_grad = generate_expect_backward_output(torch_x, dim=dim, keepdim=keepdim)

    ms_x = ms.Tensor(x_np)
    out = amin_forward(mode, ms_x, dim=dim, keepdim=keepdim)
    out_grad = amin_backward(mode, ms_x, dim=dim, keepdim=keepdim)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), out_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_amin_non_contiguous(mode):
    """
    Feature: non-contiguous input.
    Description: compare amin on transposed (non-contiguous) inputs.
    Expectation: forward and backward results match torch.
    """
    _set_mode(mode)
    x_np = generate_random_input((2, 3, 4), np.float32)
    dim = 0
    keepdim = False

    torch_x = torch.tensor(x_np, dtype=torch.float32).transpose(0, 1)
    ms_x = ms.Tensor(x_np).transpose(0, 1)
    assert not torch_x.is_contiguous()
    assert not ms_x.is_contiguous()

    expect = generate_expect_forward_output(torch_x, dim=dim, keepdim=keepdim)
    expect_grad = generate_expect_backward_output(torch_x, dim=dim, keepdim=keepdim)

    out = amin_forward(mode, ms_x, dim=dim, keepdim=keepdim)
    out_grad = amin_backward(mode, ms_x, dim=dim, keepdim=keepdim)

    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), out_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("has_dynamic_rank", [False, True])
def test_amin_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape/rank support.
    Description: run amin with dynamic shapes and random dims.
    Expectation: forward and backward results and shape match torch.
    """
    _set_mode(mode)
    base_shapes = [
        (None, 3),
        (5, None),
        (None, None),
        (2, None, 4),
    ]
    if has_dynamic_rank:
        base_shapes.extend([(None,), (3, None, None, 2)])

    for dynamic_shape in base_shapes:
        concrete_shape = []
        for d in dynamic_shape:
            concrete_shape.append(np.random.randint(1, 11) if d is None else d)
        concrete_shape = tuple(concrete_shape)

        x_np = generate_random_input(concrete_shape, np.float32)
        torch_x = torch.tensor(x_np, dtype=torch.float32)
        ms_x = ms.Tensor(x_np)

        # choose dim None or a valid axis
        if len(concrete_shape) == 0:
            dim = None
        else:
            dim = np.random.randint(-len(concrete_shape), len(concrete_shape))

        expect = generate_expect_forward_output(torch_x, dim=dim, keepdim=False)
        expect_grad = generate_expect_backward_output(torch_x, dim=dim, keepdim=False)

        out = amin_forward(mode, ms_x, dim=dim, keepdim=False)
        out_grad = amin_backward(mode, ms_x, dim=dim, keepdim=False)

        allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad.detach().numpy(), out_grad.asnumpy(), equal_nan=True)
        assert out.shape == expect.shape


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_amin_vmap(mode, batch_size):
    """
    Feature: vmap support.
    Description: vmap over batch dimension for amin.
    Expectation: forward and backward results match per-sample torch.amin.
    """
    _set_mode(mode)

    x_np = generate_random_input((batch_size, 3, 4), np.float32)
    dim = 1
    keepdim = False

    ms_x = ms.Tensor(x_np)

    def f(a):
        return mint.amin(a, dim=dim, keepdim=keepdim)

    def f_grad(a):
        return ops.grad(f, (0,))(a)

    out = vmap(f, in_axes=0)(ms_x)
    out_grad = vmap(f_grad, in_axes=0)(ms_x)

    expect = []
    expect_grad = []
    torch_x = torch.tensor(x_np, dtype=torch.float32)
    for i in range(batch_size):
        expect.append(torch.amin(torch_x[i], dim=dim, keepdim=keepdim).detach().numpy())
        torch_xi = torch_x[i].detach().clone().requires_grad_(True)
        out_i = torch.amin(torch_xi, dim=dim, keepdim=keepdim)
        out_i.backward(torch.ones_like(out_i))
        expect_grad.append(torch_xi.grad.detach().numpy())
    expect = np.stack(expect, axis=0)
    expect_grad = np.stack(expect_grad, axis=0)

    allclose_nparray(expect, out.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad, out_grad.asnumpy(), equal_nan=True)
