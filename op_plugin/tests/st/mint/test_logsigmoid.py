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
"""logsigmoid op test case"""
# pylint: disable=unused-variable,import-error
import numpy as np
import pytest
import torch
from torch import nn
import mindspore as ms
from mindspore import jit, mint, ops, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


np.random.seed(42)


def _gen_random_input(shape, dtype):
    return np.random.uniform(-3.0, 3.0, shape).astype(dtype)


def logsigmoid_forward_func(x):
    """Forward helper for mint.nn.LogSigmoid."""
    return mint.nn.LogSigmoid()(x)


def logsigmoid_backward_func(x):
    """Backward helper for mint.nn.LogSigmoid."""
    def forward(xx):
        return logsigmoid_forward_func(xx)

    def sum_forward(xx):
        return forward(xx).sum()

    grad_fn = ops.grad(sum_forward, (0,))
    return grad_fn(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logsigmoid_std(mode):
    """
    Feature: Standard forward and backward for mint.nn.LogSigmoid.
    Description: Test LogSigmoid with normal inputs and compare with PyTorch.
    Expectation: Output and gradients match PyTorch nn.LogSigmoid.
    """
    x_np = _gen_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = nn.LogSigmoid()(torch_x)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.detach().numpy()

    ms_x = ms.Tensor(x_np)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        ms_out = logsigmoid_forward_func(ms_x)
        ms_grad = logsigmoid_backward_func(ms_x)
    else:
        ms_out = (jit(logsigmoid_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x)
        ms_grad = (jit(logsigmoid_backward_func, backend="ms_backend",
                       jit_level="O0"))(ms_x)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32])
def test_logsigmoid_dtype_coverage(mode, dtype):
    """
    Feature: Data type coverage for mint.nn.LogSigmoid.
    Description: Test LogSigmoid with float16/float32.
    Expectation: Results match PyTorch for each dtype.
    """
    x_np = _gen_random_input((3, 4), dtype)
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
    }
    torch_x = torch.tensor(x_np, dtype=torch_dtype_map.get(dtype, torch.float32), requires_grad=True)
    torch_out = nn.LogSigmoid()(torch_x)
    expect = torch_out.detach().numpy()

    ms_x = ms.Tensor(x_np)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        ms_out = logsigmoid_forward_func(ms_x)
    else:
        ms_out = (jit(logsigmoid_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x)
    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        torch_out.sum().backward()
        expect_grad = torch_x.grad.detach().numpy()
        if mode == "pynative":
            ms_grad = logsigmoid_backward_func(ms_x)
        else:
            ms_grad = (jit(logsigmoid_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x)
        allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logsigmoid_empty_tensor(mode):
    """
    Feature: Empty tensor support for mint.nn.LogSigmoid.
    Description: Test LogSigmoid with shapes containing zero-sized dimensions.
    Expectation: Results match PyTorch for empty tensors.
    """
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x_np = _gen_random_input(shape, np.float32)
        torch_x = torch.tensor(x_np, requires_grad=True)
        torch_out = nn.LogSigmoid()(torch_x)
        expect = torch_out.detach().numpy()

        ms_x = ms.Tensor(x_np)
        if mode == "pynative":
            ms.context.set_context(mode=ms.PYNATIVE_MODE)
            ms_out = logsigmoid_forward_func(ms_x)
            ms_grad = logsigmoid_backward_func(ms_x)
        else:
            ms_out = (jit(logsigmoid_forward_func, backend="ms_backend",
                          jit_level="O0"))(ms_x)
            ms_grad = (jit(logsigmoid_backward_func, backend="ms_backend",
                           jit_level="O0"))(ms_x)
        allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
        torch_out.sum().backward()
        expect_grad = torch_x.grad.detach().numpy()
        allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logsigmoid_inf_nan(mode):
    """
    Feature: Inf/NaN input support for mint.nn.LogSigmoid.
    Description: Test LogSigmoid with inf and nan values.
    Expectation: Results match PyTorch (including NaN propagation).
    """
    x_np = np.array([[0.0, np.nan], [np.inf, -1.0]], dtype=np.float32)
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = nn.LogSigmoid()(torch_x)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.detach().numpy()

    ms_x = ms.Tensor(x_np)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        ms_out = logsigmoid_forward_func(ms_x)
        ms_grad = logsigmoid_backward_func(ms_x)
    else:
        ms_out = (jit(logsigmoid_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x)
        ms_grad = (jit(logsigmoid_backward_func, backend="ms_backend",
                       jit_level="O0"))(ms_x)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logsigmoid_bf16(mode):
    """
    Feature: bfloat16 coverage for mint.nn.LogSigmoid.
    Description: Test LogSigmoid with bfloat16 input and compare in float32.
    Expectation: Results match PyTorch bfloat16 (float32 compare).
    """
    x_np = _gen_random_input((3, 4), np.float32)
    torch_x = torch.tensor(x_np, dtype=torch.bfloat16, requires_grad=True)
    torch_out = nn.LogSigmoid()(torch_x)
    torch_out.sum().backward()
    expect = torch_out.float().detach().numpy()
    expect_grad = torch_x.grad.float().detach().numpy()

    ms_x = ms.Tensor(x_np, dtype=ms.bfloat16)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        ms_out = logsigmoid_forward_func(ms_x).astype(ms.float32)
        ms_grad = logsigmoid_backward_func(ms_x).astype(ms.float32)
    else:
        ms_out = (jit(logsigmoid_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x).astype(ms.float32)
        ms_grad = (jit(logsigmoid_backward_func, backend="ms_backend",
                       jit_level="O0"))(ms_x).astype(ms.float32)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logsigmoid_non_contiguous(mode):
    """
    Feature: Non-contiguous input support for mint.nn.LogSigmoid.
    Description: Test LogSigmoid with transposed (non-contiguous) inputs.
    Expectation: Results match PyTorch for non-contiguous tensors.
    """
    x_np = _gen_random_input((2, 3, 4), np.float32)
    torch_base = torch.tensor(x_np, requires_grad=True)
    torch_x = torch_base.transpose(0, 1)
    torch_x.retain_grad()
    torch_out = nn.LogSigmoid()(torch_x)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.detach().numpy()

    ms_x = mint.transpose(ms.Tensor(x_np), 0, 1)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        ms_out = logsigmoid_forward_func(ms_x)
        ms_grad = logsigmoid_backward_func(ms_x)
    else:
        ms_out = (jit(logsigmoid_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x)
        ms_grad = (jit(logsigmoid_backward_func, backend="ms_backend",
                       jit_level="O0"))(ms_x)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logsigmoid_functional(mode):
    """
    Feature: Functional API coverage for mint.nn.LogSigmoid.
    Description: Test mint.nn.functional.logsigmoid with forward and backward.
    Expectation: Results match PyTorch.
    """
    x_np = _gen_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = nn.LogSigmoid()(torch_x)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.detach().numpy()

    ms_x = ms.Tensor(x_np)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        ms_out = mint.nn.functional.logsigmoid(ms_x)
        ms_grad = ops.grad(lambda x: mint.nn.functional.logsigmoid(x).sum(), (0,))(ms_x)
    else:
        def fwd(x):
            return mint.nn.functional.logsigmoid(x)
        def bwd(x):
            return ops.grad(lambda a: mint.nn.functional.logsigmoid(a).sum(), (0,))(x)
        ms_out = (jit(fwd, backend="ms_backend", jit_level="O0"))(ms_x)
        ms_grad = (jit(bwd, backend="ms_backend", jit_level="O0"))(ms_x)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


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
def test_logsigmoid_dimensions(mode, shape):
    """
    Feature: dimension coverage 0D-8D for mint.nn.LogSigmoid.
    Description: Test LogSigmoid with inputs from 0D to 8D shapes.
    Expectation: Results match PyTorch for each shape.
    """
    if shape == ():
        x_np = np.array(0.0, dtype=np.float32)
    else:
        x_np = _gen_random_input(shape, np.float32)
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = nn.LogSigmoid()(torch_x)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.detach().numpy()

    ms_x = ms.Tensor(x_np)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        ms_out = logsigmoid_forward_func(ms_x)
        ms_grad = logsigmoid_backward_func(ms_x)
    else:
        ms_out = (jit(logsigmoid_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x)
        ms_grad = (jit(logsigmoid_backward_func, backend="ms_backend",
                       jit_level="O0"))(ms_x)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_logsigmoid_vmap(mode, batch_size):
    """
    Feature: vmap support for mint.nn.LogSigmoid.
    Description: Test LogSigmoid with vmap over batch dimension.
    Expectation: Results match PyTorch when applying LogSigmoid per batch.
    """
    x_np = _gen_random_input((batch_size, 4, 6), np.float32)
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = nn.LogSigmoid()(torch_x)
    expect = torch_out.detach().numpy()

    def vmap_forward(x):
        return logsigmoid_forward_func(x)
    ms_x = ms.Tensor(x_np)
    vmap_logsigmoid = vmap(vmap_forward, in_axes=0)
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        ms_out = vmap_logsigmoid(ms_x)
    else:
        ms_out = (jit(vmap_logsigmoid, backend="ms_backend",
                      jit_level="O0"))(ms_x)
    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)

    torch_out.sum().backward()
    expect_grad = torch_x.grad.detach().numpy()

    def forward_fn(x):
        return vmap_logsigmoid(x).sum()
    grad_fn = ops.grad(forward_fn, (0,))
    if mode == "pynative":
        ms_grad = grad_fn(ms_x)
    else:
        ms_grad = (jit(grad_fn, backend="ms_backend",
                       jit_level="O0"))(ms_x)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logsigmoid_dynamic_shape(mode):
    """
    Feature: Dynamic shape support for mint.nn.LogSigmoid.
    Description: One graph compiled with dynamic placeholder; run with multiple concrete shapes.
    Expectation: Output shape and values match PyTorch for each concrete shape.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        forward_fn = logsigmoid_forward_func
        backward_fn = logsigmoid_backward_func
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        x_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)
        forward_fn = jit(
            logsigmoid_forward_func,
            input_signature=(x_dyn,),
            backend="ms_backend",
            jit_level="O0",
        )
        backward_fn = jit(
            logsigmoid_backward_func,
            input_signature=(x_dyn,),
            backend="ms_backend",
            jit_level="O0",
        )

    concrete_shapes = [(2, 3), (5, 4), (1, 10)]
    for shape in concrete_shapes:
        x_np = _gen_random_input(shape, np.float32)
        torch_x = torch.tensor(x_np, requires_grad=True)
        torch_out = nn.LogSigmoid()(torch_x)
        torch_out.sum().backward()
        expect = torch_out.detach().numpy()
        expect_grad = torch_x.grad.detach().numpy()

        ms_x = ms.Tensor(x_np)
        ms_out = forward_fn(ms_x)
        ms_grad = backward_fn(ms_x)

        allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
