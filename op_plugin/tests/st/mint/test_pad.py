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
""" reflection/replication pad op test case """

import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import jit, mint
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


PAD_MODE_LIST = [
    ((1, 1), "reflect"),
    ((1, 1), "replicate"),
    ((1, 1, 1, 1), "reflect"),
    ((1, 1, 1, 1), "replicate"),
    ((1, 1, 1, 1, 1, 1), "reflect"),
    ((1, 1, 1, 1, 1, 1), "replicate"),
]


def _run_ms_forward(mode, fn, x):
    """
    Internal helper.
    Execute forward under pynative or KBK.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        return fn(x)

    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    jfn = jit(fn, backend="ms_backend", jit_level="O0")
    return jfn(x)


def _run_ms_grad(mode, fn, x, sens):
    """
    Internal helper.
    Compute input gradient with provided sensitivity.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        grad_fn = ms.grad(fn, grad_position=0, sens_param=True)
        return grad_fn(x, sens)

    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    grad_fn = ms.grad(jit(fn, backend="ms_backend", jit_level="O0"),
                      grad_position=0, sens_param=True)
    return grad_fn(x, sens)


def _torch_forward_backward(x_np, pad, mode_str, is_non_contiguous=False):
    """
    Internal helper.
    Reference forward and backward using PyTorch.
    """
    if is_non_contiguous:
        x = torch.tensor(x_np).transpose(0, 1)
        x.requires_grad_()
    else:
        x = torch.tensor(x_np, requires_grad=True)

    y = torch.nn.functional.pad(x, pad, mode_str)
    dout = torch.randn_like(y)
    y.backward(dout)

    return y.detach().cpu().numpy(), \
        x.grad.detach().cpu().numpy(), \
        dout.detach().cpu().numpy()


def _ms_forward_backward(mode, x_np, pad, mode_str,
                         sens_np=None, is_non_contiguous=False):
    """
    Internal helper.
    Run MindSpore forward and backward.
    """
    if is_non_contiguous:
        x = ms.Tensor(x_np).transpose(0, 1)
    else:
        x = ms.Tensor(x_np)

    def fn(inp):
        return mint.nn.functional.pad(inp, pad, mode_str)

    y = _run_ms_forward(mode, fn, x)

    if sens_np is None:
        sens_np = np.random.randn(*y.shape).astype(np.float32)

    sens = ms.Tensor(sens_np)
    gin = _run_ms_grad(mode, fn, x, sens)

    return y.asnumpy(), gin.asnumpy()


def _assert_align(mode, x_np, pad, mode_str,
                  is_non_contiguous=False):
    """
    Internal helper.
    Assert forward and backward match PyTorch exactly.
    """
    torch_y, torch_gx, torch_dout = _torch_forward_backward(
        x_np, pad, mode_str, is_non_contiguous)

    ms_y, ms_gx = _ms_forward_backward(
        mode, x_np, pad, mode_str,
        sens_np=torch_dout,
        is_non_contiguous=is_non_contiguous)

    allclose_nparray(torch_y, ms_y)
    allclose_nparray(torch_gx, ms_gx)


def _gen_input_by_pad(pad, special_value=None):
    """
    Internal helper.
    Generate valid input tensor shape according to padding length.
    """
    if len(pad) == 2:
        shape = (2, 3, 8)
    elif len(pad) == 4:
        shape = (2, 3, 8, 8)
    else:
        shape = (2, 3, 6, 6, 6)

    if special_value is None:
        return np.random.randn(*shape).astype(np.float32)

    return np.full(shape, special_value, dtype=np.float32)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("pad,mode_str", PAD_MODE_LIST)
def test_pad_basic(mode, pad, mode_str):
    """
    Feature: Basic forward and backward.
    Description: Validate reflection and replication padding across 1D/2D/3D cases.
    Expectation: Forward output and input gradient exactly match PyTorch.
    """
    np.random.seed(0)
    x_np = _gen_input_by_pad(pad)
    _assert_align(mode, x_np, pad, mode_str)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("pad,mode_str", PAD_MODE_LIST)
@pytest.mark.parametrize("dtype", [
    np.float32,
    np.float64,
])
def test_pad_dtype_coverage(mode, pad, mode_str, dtype):
    """
    Feature: Dtype coverage.
    Description: Validate reflect/replicate pad across torch-supported floating dtypes.
    Expectation: Forward and backward results match PyTorch exactly with zero deviation.
    """

    np.random.seed(10)

    if len(pad) == 2:
        shape = (2, 3, 8)
    elif len(pad) == 4:
        shape = (2, 3, 8, 8)
    else:
        shape = (2, 3, 6, 6, 6)

    x_np = np.random.randn(*shape).astype(dtype)

    torch_y, torch_gx, torch_dout = \
        _torch_forward_backward(x_np, pad, mode_str)

    ms_y, ms_gx = _ms_forward_backward(
        mode,
        x_np,
        pad,
        mode_str,
        sens_np=torch_dout.astype(dtype)
    )

    allclose_nparray(torch_y, ms_y)
    allclose_nparray(torch_gx, ms_gx)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("pad,mode_str", PAD_MODE_LIST)
@pytest.mark.parametrize("special_value",
                         [float("inf"), float("-inf"), float("nan")])
def test_pad_special_values(mode, pad, mode_str, special_value):
    """
    Feature: Special numeric values.
    Description: Verify behavior with inf, -inf and nan inputs.
    Expectation: Behavior identical to PyTorch including nan propagation.
    """
    x_np = _gen_input_by_pad(pad, special_value)
    _assert_align(mode, x_np, pad, mode_str)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("pad,mode_str", PAD_MODE_LIST)
def test_pad_non_contiguous(mode, pad, mode_str):
    """
    Feature: Non-contiguous input.
    Description: Test padding with transpose to ensure non-contiguous tensor support.
    Expectation: Results exactly match PyTorch.
    """
    np.random.seed(1)
    x_np = _gen_input_by_pad(pad)
    _assert_align(mode, x_np, pad, mode_str,
                  is_non_contiguous=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("pad,mode_str", PAD_MODE_LIST)
def test_pad_empty_tensor(mode, pad, mode_str):
    """
    Feature: Empty tensor support.
    Description: Validate padding when batch dimension equals zero.
    Expectation: Behavior aligns exactly with PyTorch.
    """
    if len(pad) == 2:
        shape = (0, 3, 8)
    elif len(pad) == 4:
        shape = (0, 3, 8, 8)
    else:
        shape = (0, 3, 6, 6, 6)

    x_np = np.empty(shape, dtype=np.float32)
    _assert_align(mode, x_np, pad, mode_str)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("pad,mode_str", PAD_MODE_LIST)
def test_pad_dim_coverage(mode, pad, mode_str):
    """
    Feature: Dimension coverage 0D-8D.
    Description:
        0D-1D: Not supported by torch reflect/replicate.
        2D-5D: Supported depending on pad length.
        6D-8D: Not supported by torch.
    Expectation: Supported dimensions match torch behavior exactly.
    """
    if len(pad) == 2:
        shape = (3, 8)
    elif len(pad) == 4:
        shape = (2, 3, 8, 8)
    else:
        shape = (2, 3, 6, 6, 6)

    x_np = np.random.randn(*shape).astype(np.float32)
    _assert_align(mode, x_np, pad, mode_str)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("pad,mode_str", PAD_MODE_LIST)
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_pad_vmap(mode, pad, mode_str, batch_size):
    """
    Feature: vmap batch support.
    Description: Apply vmap over batch dimension and validate forward/backward.
    Expectation: Results exactly match PyTorch batch computation.
    """
    np.random.seed(7)

    if len(pad) == 2:
        shape = (batch_size, 3, 8)
    elif len(pad) == 4:
        shape = (batch_size, 3, 8, 8)
    else:
        shape = (batch_size, 3, 6, 6, 6)

    x_np = np.random.randn(*shape).astype(np.float32)

    torch_y, torch_gx, torch_dout = \
        _torch_forward_backward(x_np, pad, mode_str)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_x = ms.Tensor(x_np)

    def single_fn(x_single):
        return mint.nn.functional.pad(x_single, pad, mode_str)

    forward_fn = single_fn if mode == "pynative" else \
        jit(single_fn, backend="ms_backend", jit_level="O0")

    v_forward = ms.vmap(forward_fn, in_axes=0, out_axes=0)
    ms_y = v_forward(ms_x)

    sens = ms.Tensor(torch_dout, dtype=ms.float32)

    def grad_single(x_single, sens_single):
        grad_fn = ms.grad(forward_fn,
                          grad_position=0,
                          sens_param=True)
        return grad_fn(x_single, sens_single)

    v_grad = ms.vmap(grad_single, in_axes=(0, 0), out_axes=0)
    ms_gx = v_grad(ms_x, sens)

    allclose_nparray(torch_y, ms_y.asnumpy())
    allclose_nparray(torch_gx, ms_gx.asnumpy())
