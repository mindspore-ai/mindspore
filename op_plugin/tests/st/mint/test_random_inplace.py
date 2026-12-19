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
"""Tensor.random_ inplace op test case."""

import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import ops, jit, mint
from tests.utils.mark_utils import arg_mark


def set_mode(mode):
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def random_inplace_forward(x, from_, to):
    x = x + 1
    return x.random_(from_, to)


def random_inplace_backward(x, from_, to):
    grad_fn = ops.grad(random_inplace_forward, (0,))
    return grad_fn(x, from_, to)


KBK_RANDOM_FORWARD = jit(random_inplace_forward, backend="ms_backend", jit_level="O0")
KBK_RANDOM_BACKWARD = jit(random_inplace_backward, backend="ms_backend", jit_level="O0")


def ms_forward(mode, x, from_, to):
    if mode == "pynative":
        return random_inplace_forward(x, from_, to)
    return KBK_RANDOM_FORWARD(x, from_, to)


def ms_backward(mode, x, from_, to):
    if mode == "pynative":
        return random_inplace_backward(x, from_, to)
    return KBK_RANDOM_BACKWARD(x, from_, to)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [ms.float32, ms.float64])
def test_random_inplace_basic(mode, dtype):
    """
    Feature: Tensor.random_ basic.
    Description: Check value range, dtype, shape and gradient.
    Expectation: Values in [from_, to), gradients are zeros.
    """
    set_mode(mode)
    np.random.seed(0)
    shape = (4, 5)
    from_ = 0
    to = 10
    x_np = np.random.rand(*shape).astype(np.float64)
    ms_x = ms.Tensor(x_np, dtype=dtype)
    out = ms_forward(mode, ms_x, from_, to)
    out_np = out.asnumpy()
    assert out_np.shape == shape
    assert out_np.dtype == ms_x.asnumpy().dtype
    assert np.all(out_np >= from_)
    assert np.all(out_np < to)
    gx = ms_backward(mode, ms.Tensor(x_np, dtype=dtype), from_, to)
    gx_np = gx.asnumpy()
    assert gx_np.shape == shape
    assert gx_np.dtype == ms_x.asnumpy().dtype
    assert np.all(gx_np == 0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_random_inplace_randomness(mode):
    """
    Feature: Tensor.random_ randomness.
    Description: Two calls without explicit generator should produce different samples.
    Expectation: Outputs differ with high probability.
    """
    set_mode(mode)
    np.random.seed(1)
    shape = (8, 8)
    from_ = 0
    to = 1000
    x1_np = np.random.rand(*shape).astype(np.float32)
    x2_np = np.random.rand(*shape).astype(np.float32)
    ms_x1 = ms.Tensor(x1_np, dtype=ms.float32)
    ms_x2 = ms.Tensor(x2_np, dtype=ms.float32)
    out1 = ms_forward(mode, ms_x1, from_, to).asnumpy()
    out2 = ms_forward(mode, ms_x2, from_, to).asnumpy()
    assert np.any(out1 != out2)
    gx1 = ms_backward(mode, ms.Tensor(x1_np, dtype=ms.float32), from_, to)
    gx2 = ms_backward(mode, ms.Tensor(x2_np, dtype=ms.float32), from_, to)
    assert np.all(gx1.asnumpy() == 0)
    assert np.all(gx2.asnumpy() == 0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_random_inplace_match_pytorch_range(mode):
    """
    Feature: Tensor.random_ interval semantics.
    Description: Compare value range behavior with PyTorch tensor.random_.
    Expectation: MindSpore and PyTorch both generate integers in [from_, to).
    """
    set_mode(mode)
    np.random.seed(2)
    shape = (3, 7)
    from_ = 5
    to = 17
    base_np = np.random.rand(*shape).astype(np.float32)
    ms_x = ms.Tensor(base_np.copy(), dtype=ms.float32)
    pt_x = torch.tensor(base_np.copy(), dtype=torch.float32)
    ms_out = ms_forward(mode, ms_x, from_, to).asnumpy()
    pt_out = pt_x.random_(from_, to).detach().cpu().numpy()
    assert np.all(ms_out >= from_)
    assert np.all(ms_out < to)
    assert np.all(pt_out >= from_)
    assert np.all(pt_out < to)
    gx = ms_backward(mode, ms.Tensor(base_np.copy(), dtype=ms.float32), from_, to)
    assert np.all(gx.asnumpy() == 0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_random_inplace_empty(mode):
    """
    Feature: Tensor.random_ with empty tensor.
    Description: Empty tensor shape (0, 4) should be supported and keep shape.
    Expectation: No crash, shape/dtype correct, gradients are zeros.
    """
    set_mode(mode)
    shape = (0, 4)
    from_ = 0
    to = 10
    x_np = np.random.rand(*shape).astype(np.float32)
    ms_x = ms.Tensor(x_np, dtype=ms.float32)
    out = ms_forward(mode, ms_x, from_, to)
    out_np = out.asnumpy()
    assert out_np.shape == shape
    assert out_np.dtype == np.dtype(np.float32)
    gx = ms_backward(mode, ms.Tensor(x_np, dtype=ms.float32), from_, to)
    gx_np = gx.asnumpy()
    assert gx_np.shape == shape
    assert gx_np.dtype == np.dtype(np.float32)
    assert gx_np.size == 0


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_random_inplace_nan_inf_input(mode):
    """
    Feature: Tensor.random_ with nan and inf in input.
    Description: Input special values should be ignored and replaced by finite random numbers.
    Expectation: Output has no nan/inf and lies in [from_, to), gradients are zeros.
    """
    set_mode(mode)
    from_ = 0
    to = 10
    x_np = np.array([[np.nan, np.inf, -np.inf, 1.0]], dtype=np.float32)
    ms_x = ms.Tensor(x_np, dtype=ms.float32)
    out = ms_forward(mode, ms_x, from_, to)
    out_np = out.asnumpy()
    assert out_np.shape == x_np.shape
    assert np.all(np.isfinite(out_np))
    assert np.all(out_np >= from_)
    assert np.all(out_np < to)
    gx = ms_backward(mode, ms.Tensor(x_np, dtype=ms.float32), from_, to)
    gx_np = gx.asnumpy()
    assert gx_np.shape == x_np.shape
    assert np.all(gx_np == 0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "input_shape",
    [
        (),
        (5,),
        (2, 3),
        (2, 3, 4),
        (1, 2, 3, 4, 5),
        (1, 2, 3, 4, 2, 2),
        (1, 1, 2, 2, 2, 2, 2, 2),
    ],
)
def test_random_inplace_dimensions(mode, input_shape):
    """
    Feature: Tensor.random_ with various shapes (0D-8D).
    Description: Cover multiple input dimensions.
    Expectation: Shape/dtype preserved and gradients are zeros.
    """
    set_mode(mode)
    from_ = 0
    to = 100
    if input_shape == ():
        x_np = np.array(0.5, dtype=np.float32)
    else:
        x_np = np.random.rand(*input_shape).astype(np.float32)
    ms_x = ms.Tensor(x_np, dtype=ms.float32)
    out = ms_forward(mode, ms_x, from_, to)
    out_np = out.asnumpy()
    assert out_np.shape == x_np.shape
    assert out_np.dtype == np.dtype(np.float32)
    assert np.all(out_np >= from_)
    assert np.all(out_np < to)
    gx = ms_backward(mode, ms.Tensor(x_np, dtype=ms.float32), from_, to)
    gx_np = gx.asnumpy()
    assert gx_np.shape == x_np.shape
    assert gx_np.dtype == np.dtype(np.float32)
    assert np.all(gx_np == 0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_random_inplace_non_contiguous(mode):
    """
    Feature: Tensor.random_ with non-contiguous input.
    Description: Use mint.transpose to construct non-contiguous Tensor and apply random_.
    Expectation: Operation succeeds and gradients are zeros.
    """
    set_mode(mode)
    base_shape = (4, 3, 2)
    from_ = 0
    to = 50
    x_np = np.random.rand(*base_shape).astype(np.float32)
    pt_x_base = torch.tensor(x_np)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    ms_x_base = ms.Tensor(x_np)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()
    out = ms_forward(mode, ms_x, from_, to)
    out_np = out.asnumpy()
    assert out_np.shape == ms_x.shape
    assert np.all(out_np >= from_)
    assert np.all(out_np < to)
    gx = ms_backward(mode, ms_x, from_, to)
    gx_np = gx.asnumpy()
    assert gx_np.shape == ms_x.shape
    assert np.all(gx_np == 0)
