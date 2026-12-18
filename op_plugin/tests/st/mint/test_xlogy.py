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

"""xlogy op test case"""
# pylint: disable=unused-variable,import-error,too-many-locals
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import context, jit, mint, ops, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


np.random.seed(42)


def _set_mode(mode):
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def _gen_positive_input(shape, dtype):
    return np.random.uniform(0.1, 10.0, shape).astype(dtype)


def _gen_random_input(shape, dtype):
    return np.random.uniform(-3.0, 3.0, shape).astype(dtype)


def xlogy_forward_func(x, y):
    """Forward helper for mint.xlogy."""
    return mint.xlogy(x, y)


def xlogy_backward_func(x, y):
    """Backward helper for mint.xlogy."""
    return ops.grad(xlogy_forward_func, (0, 1))(x, y)


def _forward(mode, x, y):
    if mode == "pynative":
        return xlogy_forward_func(x, y)
    return jit(xlogy_forward_func, backend="ms_backend", jit_level="O0")(x, y)


def _backward(mode, x, y):
    if mode == "pynative":
        return xlogy_backward_func(x, y)
    return jit(xlogy_backward_func, backend="ms_backend", jit_level="O0")(x, y)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_xlogy_std(mode):
    """
    Feature: Standard forward and backward for mint.xlogy.
    Description: Test xlogy with normal inputs and compare with PyTorch.
    Expectation: Output and gradients match PyTorch torch.xlogy.
    """
    _set_mode(mode)
    x_np = _gen_random_input((2, 3, 4), np.float32)
    y_np = _gen_positive_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_y = torch.tensor(y_np, requires_grad=True)
    torch_out = torch.xlogy(torch_x, torch_y)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad_x = torch_x.grad.detach().numpy()
    expect_grad_y = torch_y.grad.detach().numpy()

    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    ms_out = _forward(mode, ms_x, ms_y)
    ms_grad_x, ms_grad_y = _backward(mode, ms_x, ms_y)

    allclose_nparray(expect, ms_out.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_x, ms_grad_x.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_y, ms_grad_y.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_xlogy_dtype_coverage(mode, dtype):
    """
    Feature: Data type coverage for mint.xlogy.
    Description: Test xlogy with float16/float32.
    Expectation: Results match PyTorch for each dtype.
    """
    _set_mode(mode)
    x_np = _gen_random_input((3, 3), dtype)
    y_np = _gen_positive_input((3, 3), dtype)
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x_np, dtype=torch_dtype_map.get(dtype, torch.float32), requires_grad=True)
    torch_y = torch.tensor(y_np, dtype=torch_dtype_map.get(dtype, torch.float32), requires_grad=True)
    torch_out = torch.xlogy(torch_x, torch_y)
    expect = torch_out.detach().numpy()

    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    ms_out = _forward(mode, ms_x, ms_y)
    allclose_nparray(expect, ms_out.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        torch_out.sum().backward()
        expect_grad_x = torch_x.grad.detach().numpy()
        expect_grad_y = torch_y.grad.detach().numpy()
        ms_grad_x, ms_grad_y = _backward(mode, ms_x, ms_y)
        allclose_nparray(expect_grad_x, ms_grad_x.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_y, ms_grad_y.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_xlogy_empty_tensor(mode):
    """
    Feature: Empty tensor support for mint.xlogy.
    Description: Test xlogy with shapes containing zero-sized dimensions.
    Expectation: Results match PyTorch for empty tensors.
    """
    _set_mode(mode)
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x_np = _gen_random_input(shape, np.float32)
        y_np = _gen_positive_input(shape, np.float32)
        torch_x = torch.tensor(x_np)
        torch_y = torch.tensor(y_np)
        expect = torch.xlogy(torch_x, torch_y).detach().numpy()

        ms_x = ms.Tensor(x_np)
        ms_y = ms.Tensor(y_np)
        ms_out = _forward(mode, ms_x, ms_y)
        allclose_nparray(expect, ms_out.asnumpy(), equal_nan=True)

        grad = np.ones(expect.shape, dtype=expect.dtype)
        torch_x.requires_grad = True
        torch_y.requires_grad = True
        torch_out = torch.xlogy(torch_x, torch_y)
        torch_out.backward(torch.tensor(grad))
        expect_grad_x = torch_x.grad.detach().numpy()
        expect_grad_y = torch_y.grad.detach().numpy()
        ms_grad_x, ms_grad_y = _backward(mode, ms_x, ms_y)
        allclose_nparray(expect_grad_x, ms_grad_x.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_y, ms_grad_y.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_xlogy_inf_nan(mode):
    """
    Feature: Inf/NaN input support for mint.xlogy.
    Description: Test xlogy with inf and nan values.
    Expectation: Results match PyTorch (including NaN propagation).
    """
    _set_mode(mode)
    x_np = np.array([[0.0, np.nan], [np.inf, -1.0]], dtype=np.float32)
    y_np = np.array([[1.0, 2.0], [np.inf, np.nan]], dtype=np.float32)
    torch_x = torch.tensor(x_np)
    torch_y = torch.tensor(y_np)
    expect = torch.xlogy(torch_x, torch_y).detach().numpy()

    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    ms_out = _forward(mode, ms_x, ms_y)
    allclose_nparray(expect, ms_out.asnumpy(), equal_nan=True)

    grad = np.ones(expect.shape, dtype=expect.dtype)
    torch_x.requires_grad = True
    torch_y.requires_grad = True
    torch_out = torch.xlogy(torch_x, torch_y)
    torch_out.backward(torch.tensor(grad))
    expect_grad_x = torch_x.grad.detach().numpy()
    expect_grad_y = torch_y.grad.detach().numpy()
    ms_grad_x, ms_grad_y = _backward(mode, ms_x, ms_y)
    allclose_nparray(expect_grad_x, ms_grad_x.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_y, ms_grad_y.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_xlogy_non_contiguous(mode):
    """
    Feature: Non-contiguous input support for mint.xlogy.
    Description: Test xlogy with transposed (non-contiguous) inputs.
    Expectation: Results match PyTorch for non-contiguous tensors.
    """
    _set_mode(mode)
    x_np = _gen_random_input((2, 3, 4), np.float32)
    y_np = _gen_positive_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x_np).transpose(0, 1)
    torch_y = torch.tensor(y_np).transpose(0, 1)
    expect = torch.xlogy(torch_x, torch_y).detach().numpy()

    ms_x = mint.transpose(ms.Tensor(x_np), 0, 1)
    ms_y = mint.transpose(ms.Tensor(y_np), 0, 1)
    ms_out = _forward(mode, ms_x, ms_y)
    allclose_nparray(expect, ms_out.asnumpy(), equal_nan=True)

    grad = np.ones(expect.shape, dtype=expect.dtype)
    torch_x.requires_grad = True
    torch_y.requires_grad = True
    torch_out = torch.xlogy(torch_x, torch_y)
    torch_out.backward(torch.tensor(grad))
    expect_grad_x = torch_x.grad.detach().numpy()
    expect_grad_y = torch_y.grad.detach().numpy()
    ms_grad_x, ms_grad_y = _backward(mode, ms_x, ms_y)
    allclose_nparray(expect_grad_x, ms_grad_x.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_y, ms_grad_y.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),
    (1,),
    (2, 3),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 2, 2, 3, 4),
    (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4),
    (2, 1, 2, 1, 2, 2, 3, 4),
])
def test_xlogy_dimensions(mode, shape):
    """
    Feature: Dimension coverage for mint.xlogy.
    Description: Test xlogy with 0D to 8D inputs.
    Expectation: Results match PyTorch implementation.
    """
    _set_mode(mode)
    if shape == ():
        x_np = np.array(0.5, dtype=np.float32)
        y_np = np.array(1.5, dtype=np.float32)
    else:
        x_np = _gen_random_input(shape, np.float32)
        y_np = _gen_positive_input(shape, np.float32)
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_y = torch.tensor(y_np, requires_grad=True)
    torch_out = torch.xlogy(torch_x, torch_y)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad_x = torch_x.grad.detach().numpy()
    expect_grad_y = torch_y.grad.detach().numpy()

    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    ms_out = _forward(mode, ms_x, ms_y)
    ms_grad_x, ms_grad_y = _backward(mode, ms_x, ms_y)

    allclose_nparray(expect, ms_out.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_x, ms_grad_x.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_y, ms_grad_y.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_xlogy_broadcast(mode):
    """
    Feature: Broadcast support for mint.xlogy.
    Description: Test xlogy with broadcast inputs.
    Expectation: Results match PyTorch for broadcast operations.
    """
    _set_mode(mode)
    x_np = _gen_random_input((2, 3, 1), np.float32)
    y_np = _gen_positive_input((1, 3), np.float32)
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_y = torch.tensor(y_np, requires_grad=True)
    torch_out = torch.xlogy(torch_x, torch_y)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad_x = torch_x.grad.detach().numpy()
    expect_grad_y = torch_y.grad.detach().numpy()

    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    ms_out = _forward(mode, ms_x, ms_y)
    ms_grad_x, ms_grad_y = _backward(mode, ms_x, ms_y)

    allclose_nparray(expect, ms_out.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_x, ms_grad_x.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_y, ms_grad_y.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_xlogy_value_range(mode):
    """
    Feature: Value range coverage for mint.xlogy.
    Description: Test xlogy with large positive/negative values.
    Expectation: Results match PyTorch for extreme inputs.
    """
    _set_mode(mode)
    x_np = np.array([[1e-6, -1e-6], [1e6, -1e6]], dtype=np.float32)
    y_np = np.array([[1e-6, 1e-6], [1e6, 1e6]], dtype=np.float32)
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_y = torch.tensor(y_np, requires_grad=True)
    torch_out = torch.xlogy(torch_x, torch_y)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad_x = torch_x.grad.detach().numpy()
    expect_grad_y = torch_y.grad.detach().numpy()

    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    ms_out = _forward(mode, ms_x, ms_y)
    ms_grad_x, ms_grad_y = _backward(mode, ms_x, ms_y)

    allclose_nparray(expect, ms_out.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_x, ms_grad_x.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_y, ms_grad_y.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_xlogy_vmap(mode, batch_size):
    """
    Feature: vmap coverage for mint.xlogy.
    Description: Test xlogy with vmap.
    Expectation: Results match PyTorch for vmap operations.
    """
    _set_mode(mode)
    x_np = _gen_random_input((batch_size, 2), np.float32)
    y_np = _gen_positive_input((batch_size, 2), np.float32)
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_y = torch.tensor(y_np, requires_grad=True)
    expect = torch.xlogy(torch_x, torch_y).detach().numpy()

    vmap_xlogy = vmap(xlogy_forward_func, in_axes=(0, 0))
    if mode == "KBK":
        vmap_xlogy = jit(vmap_xlogy, backend="ms_backend", jit_level="O0")
    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    ms_out = vmap_xlogy(ms_x, ms_y)
    allclose_nparray(expect, ms_out.asnumpy(), equal_nan=True)

    grad = np.ones(expect.shape, dtype=expect.dtype)
    torch_out = torch.xlogy(torch_x, torch_y)
    torch_out.backward(torch.tensor(grad))
    expect_grad_x = torch_x.grad.detach().numpy()
    expect_grad_y = torch_y.grad.detach().numpy()

    def forward_fn(x, y):
        return vmap_xlogy(x, y).sum()

    grad_fn = ops.grad(forward_fn, (0, 1))
    if mode == "KBK":
        grad_fn = jit(grad_fn, backend="ms_backend", jit_level="O0")
    ms_grad_x, ms_grad_y = grad_fn(ms_x, ms_y)
    allclose_nparray(expect_grad_x, ms_grad_x.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_y, ms_grad_y.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_xlogy_dynamic_shape(mode, has_dynamic_rank):
    """
    Feature: Dynamic shape and rank coverage for mint.xlogy.
    Description: Test xlogy with dynamic shapes and ranks.
    Expectation: Results match PyTorch for dynamic operations.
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
        concrete_shape = tuple(
            np.random.randint(1, 5) if dim is None else dim
            for dim in dynamic_shape
        )
        x_np = _gen_random_input(concrete_shape, np.float32)
        y_np = _gen_positive_input(concrete_shape, np.float32)
        torch_x = torch.tensor(x_np, requires_grad=True)
        torch_y = torch.tensor(y_np, requires_grad=True)
        torch_out = torch.xlogy(torch_x, torch_y)
        expect = torch_out.detach().numpy()

        ms_x = ms.Tensor(x_np)
        ms_y = ms.Tensor(y_np)
        ms_out = _forward(mode, ms_x, ms_y)
        allclose_nparray(expect, ms_out.asnumpy(), equal_nan=True)

        grad = np.ones(expect.shape, dtype=expect.dtype)
        torch_out.backward(torch.tensor(grad))
        expect_grad_x = torch_x.grad.detach().numpy()
        expect_grad_y = torch_y.grad.detach().numpy()
        ms_grad_x, ms_grad_y = _backward(mode, ms_x, ms_y)
        allclose_nparray(expect_grad_x, ms_grad_x.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_y, ms_grad_y.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_xlogy_scalar_variants(mode):
    """
    Feature: Scalar self/other support for mint.xlogy.
    Description: Test xlogy with scalar self/other inputs.
    Expectation: Results match PyTorch for scalar operations.
    """
    _set_mode(mode)
    x_scalar = 0.5
    y_scalar = 1.5
    x_scalar_tensor = ms.Tensor(np.array(x_scalar, dtype=np.float32))
    y_scalar_tensor = ms.Tensor(np.array(y_scalar, dtype=np.float32))
    other_np = _gen_positive_input((2, 3), np.float32)
    input_np = _gen_random_input((2, 3), np.float32)

    torch_other = torch.tensor(other_np, requires_grad=True)
    torch_input = torch.tensor(input_np, requires_grad=True)

    torch_out_self = torch.xlogy(torch.tensor(x_scalar, dtype=torch.float32), torch_other)
    torch_out_self.sum().backward()
    expect_self = torch_out_self.detach().numpy()
    expect_self_grad = torch_other.grad.detach().numpy()

    torch_other.grad = None
    torch_out_other = torch.xlogy(torch_input, torch.tensor(y_scalar, dtype=torch.float32))
    torch_out_other.sum().backward()
    expect_other = torch_out_other.detach().numpy()
    expect_other_grad = torch_input.grad.detach().numpy()

    ms_other = ms.Tensor(other_np)
    ms_input = ms.Tensor(input_np)

    def scalar_self_forward(v):
        return mint.xlogy(x_scalar_tensor, v)

    def scalar_other_forward(v):
        return mint.xlogy(v, y_scalar_tensor)

    def scalar_self_grad(v):
        return scalar_self_forward(v).sum()

    def scalar_other_grad(v):
        return scalar_other_forward(v).sum()

    if mode == "pynative":
        ms_out_self = scalar_self_forward(ms_other)
        ms_grad_self = ops.grad(scalar_self_grad, (0,))(ms_other)
        ms_out_other = scalar_other_forward(ms_input)
        ms_grad_other = ops.grad(scalar_other_grad, (0,))(ms_input)
    else:
        ms_out_self = jit(scalar_self_forward, backend="ms_backend", jit_level="O0")(ms_other)
        ms_grad_self = jit(ops.grad(scalar_self_grad, (0,)), backend="ms_backend", jit_level="O0")(ms_other)
        ms_out_other = jit(scalar_other_forward, backend="ms_backend", jit_level="O0")(ms_input)
        ms_grad_other = jit(ops.grad(scalar_other_grad, (0,)), backend="ms_backend", jit_level="O0")(ms_input)

    allclose_nparray(expect_self, ms_out_self.asnumpy(), equal_nan=True)
    allclose_nparray(expect_self_grad, ms_grad_self.asnumpy(), equal_nan=True)
    allclose_nparray(expect_other, ms_out_other.asnumpy(), equal_nan=True)
    allclose_nparray(expect_other_grad, ms_grad_other.asnumpy(), equal_nan=True)
