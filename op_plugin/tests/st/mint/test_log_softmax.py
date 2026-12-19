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
"""log_softmax op test case"""
# pylint: disable=unused-variable,import-error,too-many-locals
import numpy as np
import pytest
import torch
import torch.nn.functional as F
import mindspore as ms
from mindspore import context, jit, mint, ops, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


np.random.seed(42)


def _set_mode(mode):
    ms.set_device("CPU")
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def _gen_random_input(shape, dtype):
    return np.random.uniform(-3.0, 3.0, shape).astype(dtype)


def log_softmax_forward_func(x, dim=-1, dtype=None):
    """Forward helper for mint log_softmax."""
    if dtype is None:
        return mint.nn.functional.log_softmax(x, dim=dim)
    return mint.nn.functional.log_softmax(x, dim=dim, dtype=dtype)


def log_softmax_backward_func(x, dim=-1, dtype=None):
    """Backward helper for mint log_softmax."""
    def forward(xx):
        return log_softmax_forward_func(xx, dim=dim, dtype=dtype)
    def sum_forward(xx):
        return forward(xx).sum()
    grad_fn = ops.grad(sum_forward, (0,))
    return grad_fn(x)


def _forward(mode, x, dim=-1, dtype=None):
    if mode == "pynative":
        return log_softmax_forward_func(x, dim=dim, dtype=dtype)
    return jit(log_softmax_forward_func, backend="ms_backend", jit_level="O0")(x, dim, dtype)


def _backward(mode, x, dim=-1, dtype=None):
    if mode == "pynative":
        return log_softmax_backward_func(x, dim=dim, dtype=dtype)
    return jit(log_softmax_backward_func, backend="ms_backend", jit_level="O0")(x, dim, dtype)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_log_softmax_std(mode):
    """
    Feature: standard forward/backward for log_softmax.
    Description: test log_softmax with default-like settings.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = _gen_random_input((2, 3, 4), np.float32)
    dim = -1
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = F.log_softmax(torch_x, dim=dim)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.detach().numpy()

    ms_x = ms.Tensor(x_np)
    ms_out = _forward(mode, ms_x, dim=dim)
    ms_grad = _backward(mode, ms_x, dim=dim)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_log_softmax_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for log_softmax.
    Description: test log_softmax with float32/float64.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = _gen_random_input((3, 4), dtype)
    dim = 1
    torch_dtype_map = {
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x_np, dtype=torch_dtype_map.get(dtype, torch.float32), requires_grad=True)
    torch_out = F.log_softmax(torch_x, dim=dim)
    expect = torch_out.detach().numpy()

    ms_x = ms.Tensor(x_np)
    ms_out = _forward(mode, ms_x, dim=dim)
    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        torch_out.sum().backward()
        expect_grad = torch_x.grad.detach().numpy()
        ms_grad = _backward(mode, ms_x, dim=dim)
        allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize(
    'value_range',
    [
        (0.0, 1.0),
        (-1.0, 0.0),
        (-5.0, 5.0),
        (-1e3, 1e3),
        (1e-5, 1e5),
        (-1e5, -1e-5),
    ],
)
def test_log_softmax_numeric_ranges(mode, value_range):
    """
    Feature: numeric range coverage for log_softmax.
    Description: test log_softmax with different input value ranges.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    low, high = value_range
    x_np = np.random.uniform(low, high, (2, 3, 4)).astype(np.float32)
    dim = -1
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = F.log_softmax(torch_x, dim=dim)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.detach().numpy()

    ms_x = ms.Tensor(x_np)
    ms_out = _forward(mode, ms_x, dim=dim)
    ms_grad = _backward(mode, ms_x, dim=dim)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize(
    'ndim_shape',
    [
        (0, ()),
        (1, (4,)),
        (2, (2, 3)),
        (3, (2, 3, 4)),
        (4, (2, 2, 3, 4)),
        (5, (2, 2, 2, 3, 4)),
        (6, (2, 2, 2, 2, 3, 4)),
        (7, (2, 2, 2, 2, 2, 3, 4)),
        (8, (2, 2, 2, 2, 2, 2, 3, 4)),
    ],
    ids=['0d', '1d', '2d', '3d', '4d', '5d', '6d', '7d', '8d'],
)
def test_log_softmax_dim_nd(mode, ndim_shape):
    """
    Feature: input dimension coverage 0D-8D for log_softmax.
    Description: test log_softmax with 0D to 8D input tensors.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    _, shape = ndim_shape
    x_np = _gen_random_input(shape, np.float32)
    dim = -1 if len(shape) > 0 else 0
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = F.log_softmax(torch_x, dim=dim)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.detach().numpy()

    ms_x = ms.Tensor(x_np)
    ms_out = _forward(mode, ms_x, dim=dim)
    ms_grad = _backward(mode, ms_x, dim=dim)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_log_softmax_empty_tensor(mode):
    """
    Feature: empty tensor support for log_softmax.
    Description: test log_softmax with empty tensors.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x_np = _gen_random_input(shape, np.float32)
        dim = -1
        torch_x = torch.tensor(x_np, requires_grad=True)
        torch_out = F.log_softmax(torch_x, dim=dim)
        expect = torch_out.detach().numpy()

        ms_x = ms.Tensor(x_np)
        ms_out = _forward(mode, ms_x, dim=dim)
        allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)

        torch_out.sum().backward()
        expect_grad = torch_x.grad.detach().numpy()
        ms_grad = _backward(mode, ms_x, dim=dim)
        allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_log_softmax_inf_nan(mode):
    """
    Feature: inf/nan value handling for log_softmax.
    Description: test log_softmax with inf and nan inputs.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = np.array([[0.0, np.nan], [np.inf, -1.0]], dtype=np.float32)
    dim = -1
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = F.log_softmax(torch_x, dim=dim)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.detach().numpy()

    ms_x = ms.Tensor(x_np)
    ms_out = _forward(mode, ms_x, dim=dim)
    ms_grad = _backward(mode, ms_x, dim=dim)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_log_softmax_non_contiguous(mode):
    """
    Feature: non-contiguous input support for log_softmax.
    Description: test log_softmax with non-contiguous tensors.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = _gen_random_input((2, 3, 4), np.float32)
    dim = -1
    torch_base = torch.tensor(x_np, requires_grad=True)
    torch_x = torch_base.transpose(0, 1)
    torch_x.retain_grad()
    torch_out = F.log_softmax(torch_x, dim=dim)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.detach().numpy()

    ms_x = mint.transpose(ms.Tensor(x_np), 0, 1)
    ms_out = _forward(mode, ms_x, dim=dim)
    ms_grad = _backward(mode, ms_x, dim=dim)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_log_softmax_vmap(mode, batch_size):
    """
    Feature: vmap support for log_softmax.
    Description: test log_softmax under vmap with batch 8/16/32/64/128.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = _gen_random_input((batch_size, 4, 6), np.float32)
    dim = -1
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = F.log_softmax(torch_x, dim=dim)
    expect = torch_out.detach().numpy()

    def vmap_forward(x):
        return log_softmax_forward_func(x, dim=dim)
    vmap_log_softmax = vmap(vmap_forward, in_axes=0)
    if mode == "KBK":
        vmap_log_softmax = jit(vmap_log_softmax, backend="ms_backend", jit_level="O0")
    ms_x = ms.Tensor(x_np)
    ms_out = vmap_log_softmax(ms_x)
    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)

    torch_out.sum().backward()
    expect_grad = torch_x.grad.detach().numpy()

    def forward_fn(x):
        return vmap_log_softmax(x).sum()
    grad_fn = ops.grad(forward_fn, (0,))
    if mode == "KBK":
        grad_fn = jit(grad_fn, backend="ms_backend", jit_level="O0")
    ms_grad = grad_fn(ms_x)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_log_softmax_dynamic_shape(mode):
    """
    Feature: dynamic shape support for log_softmax.
    Description: one graph compiled with dynamic placeholder; run with multiple concrete shapes.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    dim = -1
    if mode == "pynative":
        def forward_fn(x):
            return log_softmax_forward_func(x, dim=dim)
        def backward_fn(x):
            return log_softmax_backward_func(x, dim=dim)
    else:
        x_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)

        def forward_wrapper(x):
            return log_softmax_forward_func(x, dim=dim)

        def backward_wrapper(x):
            return log_softmax_backward_func(x, dim=dim)

        forward_fn = jit(
            forward_wrapper,
            input_signature=(x_dyn,),
            backend="ms_backend",
            jit_level="O0",
        )
        backward_fn = jit(
            backward_wrapper,
            input_signature=(x_dyn,),
            backend="ms_backend",
            jit_level="O0",
        )

    concrete_shapes = [(2, 3), (5, 4), (1, 10)]
    for shape in concrete_shapes:
        x_np = _gen_random_input(shape, np.float32)
        torch_x = torch.tensor(x_np, requires_grad=True)
        torch_out = F.log_softmax(torch_x, dim=dim)
        torch_out.sum().backward()
        expect = torch_out.detach().numpy()
        expect_grad = torch_x.grad.detach().numpy()

        ms_x = ms.Tensor(x_np)
        ms_out = forward_fn(ms_x)
        ms_grad = backward_fn(ms_x)

        allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
