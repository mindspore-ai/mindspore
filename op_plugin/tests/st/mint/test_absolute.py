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
"""tensor.absolute op test case"""
# pylint: disable=unused-variable,import-error,too-many-locals
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import context, ops, vmap, jit, mint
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
    return np.random.uniform(-1, 1, shape).astype(dtype)


def tensor_absolute_forward(x):
    """Forward helper: Tensor.absolute()."""
    return x.absolute()


def tensor_absolute_backward(x):
    """Backward helper: gradient of sum(absolute(x)) w.r.t. x."""
    def sum_forward(xx):
        return tensor_absolute_forward(xx).sum()

    return ops.grad(sum_forward, (0,))(x)


KBK_ABSOLUTE_FORWARD = jit(tensor_absolute_forward, backend="ms_backend", jit_level="O0")
KBK_ABSOLUTE_BACKWARD = jit(tensor_absolute_backward, backend="ms_backend", jit_level="O0")


def _forward(mode, x):
    if mode == "pynative":
        return tensor_absolute_forward(x)
    return KBK_ABSOLUTE_FORWARD(x)


def _backward(mode, x):
    if mode == "pynative":
        return tensor_absolute_backward(x)
    return KBK_ABSOLUTE_BACKWARD(x)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_tensor_absolute_std(mode):
    """
    Feature: standard forward/backward for absolute operator.
    Description: test tensor.absolute forward and backward results.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = _gen_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = torch.abs(torch_x)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.detach().numpy()

    ms_x = ms.Tensor(x_np)
    ms_out = _forward(mode, ms_x)
    ms_grad = _backward(mode, ms_x)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_tensor_absolute_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for absolute operator.
    Description: test tensor.absolute with float16/32/64 inputs.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = _gen_random_input((3, 4), dtype)
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x_np, dtype=torch_dtype_map.get(dtype, torch.float32), requires_grad=True)
    torch_out = torch.abs(torch_x)
    expect = torch_out.detach().numpy()

    ms_x = ms.Tensor(x_np)
    ms_out = _forward(mode, ms_x)
    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        torch_out.sum().backward()
        expect_grad = torch_x.grad.detach().numpy()
        ms_grad = _backward(mode, ms_x)
        allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_tensor_absolute_empty_tensor(mode):
    """
    Feature: empty tensor coverage for absolute operator.
    Description: test tensor.absolute with empty tensor inputs.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x_np = _gen_random_input(shape, np.float32)
        torch_x = torch.tensor(x_np, requires_grad=True)
        torch_out = torch.abs(torch_x)
        expect = torch_out.detach().numpy()

        ms_x = ms.Tensor(x_np)
        ms_out = _forward(mode, ms_x)
        allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)

        torch_out.sum().backward()
        expect_grad = torch_x.grad.detach().numpy()
        ms_grad = _backward(mode, ms_x)
        allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["inf", "nan"])
def test_tensor_absolute_inf_nan(mode, special_type):
    """
    Feature: inf/nan coverage for absolute operator.
    Description: test tensor.absolute with inf or nan values.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = np.ones((2, 3, 4), dtype=np.float32)
    if special_type == "inf":
        x_np[0, 0, 0] = np.inf
        x_np[1, 0, 0] = -np.inf
    else:
        x_np[0, 0, 0] = np.nan
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = torch.abs(torch_x)
    expect = torch_out.detach().numpy()

    ms_x = ms.Tensor(x_np)
    ms_out = _forward(mode, ms_x)
    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)

    torch_out.sum().backward()
    expect_grad = torch_x.grad.detach().numpy()
    ms_grad = _backward(mode, ms_x)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_tensor_absolute_non_contiguous(mode):
    """
    Feature: non-contiguous input coverage for absolute operator.
    Description: test tensor.absolute with non-contiguous inputs.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = _gen_random_input((2, 3, 4), np.float32)
    torch_x_base = torch.tensor(x_np)
    torch_x = torch_x_base.transpose(0, 1)
    assert not torch_x.is_contiguous()

    ms_x_base = ms.Tensor(x_np)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    torch_x = torch_x.detach().clone().requires_grad_(True)
    torch_out = torch.abs(torch_x)
    expect = torch_out.detach().numpy()

    ms_out = _forward(mode, ms_x)
    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)

    torch_out.sum().backward()
    expect_grad = torch_x.grad.detach().numpy()
    ms_grad = _backward(mode, ms_x)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_tensor_absolute_vmap(mode, batch_size):
    """
    Feature: vmap coverage for absolute operator.
    Description: test tensor.absolute with vmap batch inputs.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = _gen_random_input((batch_size, 2, 3), np.float32)
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = torch.abs(torch_x)
    expect = torch_out.detach().numpy()

    vmap_abs = vmap(tensor_absolute_forward, in_axes=0)
    if mode == "KBK":
        vmap_abs = jit(vmap_abs, backend="ms_backend", jit_level="O0")
    ms_x = ms.Tensor(x_np)
    ms_out = vmap_abs(ms_x)
    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)

    torch_out.sum().backward()
    expect_grad = torch_x.grad.detach().numpy()

    def forward_fn(xx):
        return vmap_abs(xx).sum()

    ms_grad = ops.grad(forward_fn, (0,))(ms_x)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_tensor_absolute_dynamic_shape(mode):
    """
    Feature: dynamic shape support for absolute operator.
    Description: one graph compiled with dynamic placeholder; run with multiple concrete shapes.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    if mode == "pynative":
        forward_fn = tensor_absolute_forward
        backward_fn = tensor_absolute_backward
    else:
        x_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)
        forward_fn = jit(
            tensor_absolute_forward,
            input_signature=(x_dyn,),
            backend="ms_backend",
            jit_level="O0",
        )
        backward_fn = jit(
            tensor_absolute_backward,
            input_signature=(x_dyn,),
            backend="ms_backend",
            jit_level="O0",
        )

    concrete_shapes = [(2, 3), (5, 4), (1, 10)]
    for shape in concrete_shapes:
        x_np = _gen_random_input(shape, np.float32)
        torch_x = torch.tensor(x_np, requires_grad=True)
        torch_out = torch.abs(torch_x)
        torch_out.sum().backward()
        expect = torch_out.detach().numpy()
        expect_grad = torch_x.grad.detach().numpy()

        ms_x = ms.Tensor(x_np)
        ms_out = forward_fn(ms_x)
        ms_grad = backward_fn(ms_x)

        allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [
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
def test_tensor_absolute_dimensions(mode, shape):
    """
    Feature: dimension coverage 0D-8D for absolute operator.
    Description: test tensor.absolute with inputs from 0D to 8D shapes.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    if shape == ():
        x_np = np.array(-2.0, dtype=np.float32)
    else:
        x_np = _gen_random_input(shape, np.float32)
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = torch.abs(torch_x)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.detach().numpy()

    ms_x = ms.Tensor(x_np)
    ms_out = _forward(mode, ms_x)
    ms_grad = _backward(mode, ms_x)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_tensor_absolute_value_range(mode):
    """
    Feature: value range coverage for absolute operator.
    Description: test tensor.absolute with large/small values.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = np.array([1e-6, -1e-6, 1e6, -1e6], dtype=np.float32)
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = torch.abs(torch_x)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.detach().numpy()

    ms_x = ms.Tensor(x_np)
    ms_out = _forward(mode, ms_x)
    ms_grad = _backward(mode, ms_x)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_tensor_absolute_functional(mode):
    """
    Feature: functional API coverage for absolute operator.
    Description: test ops.abs with forward and backward.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = _gen_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = torch.abs(torch_x)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.detach().numpy()

    ms_x = ms.Tensor(x_np)
    if mode == "pynative":
        ms_out = ops.abs(ms_x)
        ms_grad = ops.grad(lambda x: ops.abs(x).sum(), (0,))(ms_x)
    else:
        def fwd(x):
            return ops.abs(x)
        def bwd(x):
            return ops.grad(lambda a: ops.abs(a).sum(), (0,))(x)
        ms_out = jit(fwd, backend="ms_backend", jit_level="O0")(ms_x)
        ms_grad = jit(bwd, backend="ms_backend", jit_level="O0")(ms_x)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_tensor_absolute_bf16(mode):
    """
    Feature: bfloat16 coverage for absolute operator.
    Description: test tensor.absolute with bfloat16 input and float32 compare.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = np.array([-2.0, -1.0, 1.0, 2.0], dtype=np.float32)
    torch_x = torch.tensor(x_np, dtype=torch.bfloat16, requires_grad=True)
    torch_out = torch.abs(torch_x)
    torch_out.sum().backward()
    expect = torch_out.float().detach().numpy()
    expect_grad = torch_x.grad.float().detach().numpy()

    ms_x = ms.Tensor(x_np, dtype=ms.bfloat16)
    ms_out = _forward(mode, ms_x).astype(ms.float32)
    ms_grad = _backward(mode, ms_x).astype(ms.float32)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
