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
""" binary_cross_entropy op test case """
import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import jit, mint
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def _run_ms_forward(mode, input_tensor, target, weight=None, reduction="mean"):
    """mindspore binary_cross_entropy forward"""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        return mint.nn.functional.binary_cross_entropy(input_tensor, target, weight, reduction)

    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    @jit(backend="ms_backend", jit_level="O0")
    def fn(inp, tgt, wgt):
        return mint.nn.functional.binary_cross_entropy(inp, tgt, weight=wgt, reduction=reduction)

    return fn(input_tensor, target, weight)


def _run_ms_grad_input(mode, input_tensor, target, sens, weight=None, reduction="mean"):
    """Compute dInput given output sensitivity (sens)."""
    def fn(inp, tgt, wgt):
        return mint.nn.functional.binary_cross_entropy(inp, tgt, weight=wgt, reduction=reduction)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        grad_fn = ms.grad(fn, grad_position=0, sens_param=True)
        # sens must be the LAST argument
        return grad_fn(input_tensor, target, weight, sens)

    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    grad_fn = ms.grad(jit(fn, backend="ms_backend", jit_level="O0"), grad_position=0, sens_param=True)
    return grad_fn(input_tensor, target, weight, sens)


def _ms_forward_and_grad_input(mode, input_np, target_np, weight_np=None,
                               reduction="mean", *, ms_dtype=ms.float32, sens_np=None, is_non_contiguous=False):
    """mindspore binary_cross_entropy forward and backward"""
    if is_non_contiguous:
        input_t = ms.Tensor(input_np, dtype=ms_dtype).transpose(0, 1)
        target_t = ms.Tensor(target_np, dtype=ms_dtype).transpose(0, 1)
    else:
        input_t = ms.Tensor(input_np, dtype=ms_dtype)
        target_t = ms.Tensor(target_np, dtype=ms_dtype)
    weight_t = ms.Tensor(weight_np, dtype=ms_dtype) if weight_np is not None else None

    print(input_t.is_contiguous())

    y = _run_ms_forward(mode, input_t, target_t, weight_t, reduction)

    if sens_np is None:
        sens_np = np.asarray(np.random.randn(*y.shape)).astype(np.float32)

    # sens dtype should match the output dtype for clean gradient propagation
    sens = ms.Tensor(
        sens_np,
        dtype=ms_dtype if ms_dtype in (ms.float16, ms.float32, ms.float64, ms.bfloat16) else ms.float32
    )

    gin = _run_ms_grad_input(mode, input_t, target_t, sens, weight_t, reduction)
    return y.asnumpy(), gin.asnumpy(), sens_np


def _torch_forward_and_grad_input(input_np, target_np, weight_np=None, reduction="mean", *, torch_dtype=torch.float32,
                                  is_non_contiguous=False):
    """torch binary_cross_entropy forward"""
    if is_non_contiguous:
        input_t = torch.tensor(input_np, dtype=torch_dtype).transpose(0, 1)
        input_t.requires_grad_()
        target_t = torch.tensor(target_np, dtype=torch_dtype).transpose(0, 1)
    else:
        input_t = torch.tensor(input_np, dtype=torch_dtype, requires_grad=True)
        target_t = torch.tensor(target_np, dtype=torch_dtype)
    weight_t = torch.tensor(weight_np, dtype=torch_dtype) if weight_np is not None else None

    y = torch.nn.functional.binary_cross_entropy(input_t, target_t, weight_t, reduction=reduction)
    dout = torch.randn_like(y)
    y.backward(dout)
    return y.detach().cpu().numpy(), input_t.grad.detach().cpu().numpy(), dout.detach().cpu().numpy()


def _assert_forward_backward_align_torch(mode, input_np, target_np, weight_np=None,
                                         reduction="mean", *, ms_dtype=ms.float32,
                                         torch_dtype=torch.float32, is_non_contiguous=False):
    """assert align with torch"""
    torch_y, torch_gx, torch_dout_np = _torch_forward_and_grad_input(
        input_np, target_np, weight_np, reduction, torch_dtype=torch_dtype, is_non_contiguous=is_non_contiguous
    )
    ms_y, ms_gx, _ = _ms_forward_and_grad_input(
        mode, input_np, target_np, weight_np, reduction, ms_dtype=ms_dtype, sens_np=torch_dout_np,
        is_non_contiguous=is_non_contiguous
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
@pytest.mark.parametrize("dtype_pair", [(ms.float32, torch.float32),
                                        (ms.float64, torch.float64)])
def test_binary_cross_entropy_dtype_coverage(mode, dtype_pair):
    """
    Feature: basic forward+backward.
    Description: test binary_cross_entropy with typical parameters and validate both output and input gradient.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype, torch_dtype = dtype_pair
    if ms_dtype == ms.float64:
        pytest.skip("float64 not supported")
    np.random.seed(0)
    input_np = np.random.rand(2, 3).astype(np.float32)
    target_np = np.random.rand(2, 3).astype(np.float32)
    if ms_dtype == ms.float16:
        input_np = input_np.astype(np.float16)
        target_np = target_np.astype(np.float16)
    elif ms_dtype == ms.float64:
        input_np = input_np.astype(np.float64)
        target_np = target_np.astype(np.float64)

    _assert_forward_backward_align_torch(
        mode,
        input_np,
        target_np,
        reduction="mean",
        ms_dtype=ms_dtype,
        torch_dtype=torch_dtype,
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_binary_cross_entropy_reductions(mode, reduction):
    """
    Feature: reduction options.
    Description: test binary_cross_entropy forward+backward with different reduction modes.
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(1)
    input_np = np.random.rand(2, 3).astype(np.float32)
    target_np = np.random.rand(2, 3).astype(np.float32)
    _assert_forward_backward_align_torch(
        mode,
        input_np,
        target_np,
        reduction=reduction,
        ms_dtype=ms.float32,
        torch_dtype=torch.float32,
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_binary_cross_entropy_with_weight(mode):
    """
    Feature: weight parameter.
    Description: test binary_cross_entropy forward+backward with weight tensor.
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(2)
    input_np = np.random.rand(2, 3, 3).astype(np.float32)
    target_np = np.random.rand(2, 3, 3).astype(np.float32)
    weight_np = np.random.rand(2, 3, 3).astype(np.float32)
    _assert_forward_backward_align_torch(
        mode,
        input_np,
        target_np,
        weight_np=weight_np,
        reduction="sum",
        ms_dtype=ms.float32,
        torch_dtype=torch.float32,
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_binary_cross_entropy_non_contiguous(mode):
    """
    Feature: non-contiguous input.
    Description: test binary_cross_entropy forward+backward with non-contiguous tensors.
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(6)
    input_np = np.random.rand(2, 6).astype(np.float32)
    target_np = np.random.rand(2, 6).astype(np.float32)

    _assert_forward_backward_align_torch(
        mode,
        input_np,
        target_np,
        reduction="mean",
        ms_dtype=ms.float32,
        torch_dtype=torch.float32,
        is_non_contiguous=True,
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_binary_cross_entropy_vmap_batch_sizes(mode, batch_size):
    """
    Feature: vmap support with various batch sizes.
    Description: vmap over batch dimension to apply binary_cross_entropy on each sample; verify forward+backward.
    Expectation: results match torch functional.binary_cross_entropy with reduction='none'.
    """
    np.random.seed(7)
    input_np = np.random.rand(batch_size, 3).astype(np.float32)
    target_np = np.random.rand(batch_size, 3).astype(np.float32)

    # Torch reference: elementwise loss, shape [batch, 3]
    torch_input = torch.tensor(input_np, dtype=torch.float32, requires_grad=True)
    torch_target = torch.tensor(target_np, dtype=torch.float32)
    torch_y = torch.nn.functional.binary_cross_entropy(torch_input, torch_target, reduction="none")
    torch_dout = torch.randn_like(torch_y)  # same shape [batch, 3]
    torch_y.backward(torch_dout)

    torch_y_np = torch_y.detach().cpu().numpy()
    torch_gx = torch_input.grad.detach().cpu().numpy()
    torch_dout_np = torch_dout.detach().cpu().numpy()

    # MindSpore mode setup
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_input = ms.Tensor(input_np, dtype=ms.float32)
    ms_target = ms.Tensor(target_np, dtype=ms.float32)
    ms_dout = ms.Tensor(torch_dout_np, dtype=ms.float32)

    def bce_core(inp, tgt):
        # elementwise loss, shape [3]
        return mint.nn.functional.binary_cross_entropy(inp, tgt, reduction="none")

    bce_forward = bce_core if mode == "pynative" else jit(bce_core, backend="ms_backend", jit_level="O0")
    bce_grad = ms.grad(bce_forward, grad_position=0, sens_param=True)

    # vmap forward: shape [batch, 3]
    vbce = ms.vmap(bce_forward, in_axes=(0, 0), out_axes=0)
    ms_y = vbce(ms_input, ms_target)

    def bce_with_sens(inp, tgt, sens_one):
        # sens_one shape [3], output also shape [3]
        return bce_grad(inp, tgt, sens_one)

    # vmap backward: sens is batched, shape [batch, 3] -> per-sample sens_one shape [3]
    vgrad = ms.vmap(bce_with_sens, in_axes=(0, 0, 0), out_axes=0)
    ms_gx = vgrad(ms_input, ms_target, ms_dout)

    allclose_nparray(torch_y_np, ms_y.asnumpy())
    allclose_nparray(torch_gx, ms_gx.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_binary_cross_entropy_dynamic_shape_graph(mode):
    """
    Feature: dynamic shape support.
    Description:
        - KBK: compile once with dynamic batch size and run with different sizes; verify forward+backward.
        - pynative: run with different sizes in eager; verify forward+backward.
    Expectation: results match PyTorch implementation.
    """
    if mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

        def fn(inp, tgt):
            return mint.nn.functional.binary_cross_entropy(inp, tgt)

        dyn_fn = jit(
            fn,
            backend="ms_backend",
            jit_level="O0",
            input_signature=(
                ms.Tensor(shape=[None, 3], dtype=ms.float32),
                ms.Tensor(shape=[None, 3], dtype=ms.float32),
            ),
        )

        def grad_fn(inp, tgt, sens):
            grad_inner = ms.grad(dyn_fn, grad_position=0, sens_param=True)
            return grad_inner(inp, tgt, sens)

        ms_forward = dyn_fn
        ms_backward = grad_fn
    else:
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

        def ms_forward(inp, tgt):
            return mint.nn.functional.binary_cross_entropy(inp, tgt)

        ms_backward = ms.grad(ms_forward, grad_position=0, sens_param=True)

    for n in [2, 5]:
        np.random.seed(100 + n)
        input_np = np.random.rand(n, 3).astype(np.float32)
        target_np = np.random.rand(n, 3).astype(np.float32)

        # torch forward+grad
        torch_input = torch.tensor(input_np, dtype=torch.float32, requires_grad=True)
        torch_target = torch.tensor(target_np, dtype=torch.float32)
        torch_y = torch.nn.functional.binary_cross_entropy(torch_input, torch_target)
        torch_dout = torch.randn_like(torch_y)
        torch_y.backward(torch_dout)
        torch_y_np = torch_y.detach().cpu().numpy()
        torch_gx_np = torch_input.grad.detach().cpu().numpy()

        ms_input = ms.Tensor(input_np, dtype=ms.float32)
        ms_target = ms.Tensor(target_np, dtype=ms.float32)
        ms_y = ms_forward(ms_input, ms_target)
        ms_sens = ms.Tensor(torch_dout.detach().cpu().numpy(), dtype=ms.float32)
        ms_gx = ms_backward(ms_input, ms_target, ms_sens)

        allclose_nparray(torch_y_np, ms_y.asnumpy())
        allclose_nparray(torch_gx_np, ms_gx.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("ndim", [0, 1, 2, 3, 4, 5, 6, 7, 8])
def test_binary_cross_entropy_dim_coverage(mode, ndim):
    """
    Feature: input dimensionality coverage.
    Description: cover 0D-8D by testing various dimensions.
    Expectation: behavior aligns with torch.
    """
    np.random.seed(9 + ndim)

    if ndim == 0:
        shape = ()
    elif ndim == 1:
        shape = (5,)
    elif ndim == 2:
        shape = (2, 3)
    elif ndim == 3:
        shape = (2, 3, 4)
    elif ndim == 4:
        shape = (2, 3, 4, 5)
    elif ndim == 5:
        shape = (2, 3, 4, 5, 2)
    elif ndim == 6:
        shape = (2, 3, 4, 5, 2, 2)
    elif ndim == 7:
        shape = (2, 3, 4, 5, 2, 2, 2)
    else: # ndim == 8
        shape = (2, 3, 4, 5, 2, 2, 2, 2)

    input_np = np.asarray(np.random.rand(*shape)).astype(np.float32)
    target_np = np.asarray(np.random.rand(*shape)).astype(np.float32)

    _assert_forward_backward_align_torch(
        mode,
        input_np,
        target_np,
        reduction="mean",
        ms_dtype=ms.float32,
        torch_dtype=torch.float32,
    )
