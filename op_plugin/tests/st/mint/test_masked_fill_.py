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
""" masked_fill_ op test case (inplace) """
import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import jit, mint
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def _run_ms_forward(mode, x, mask, value):
    """MindSpore masked_fill_ forward."""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        out = x.masked_fill_(mask, value)
        return out

    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    @jit(backend="ms_backend", jit_level="O0")
    def fn(inp, m, v):
        out = inp
        out = out.masked_fill_(m, v)
        return out

    return fn(x, mask, value)


def _run_ms_grad_input(mode, x, mask, value, sens):
    """
    Compute dInput for masked_fill_.

    NOTE:
        MindSpore (PyNative) forbids applying inplace operators directly on a leaf tensor that is
        being differentiated. This is consistent with PyTorch's "inplace on leaf requiring grad" rule.
        Therefore we first create a non-leaf copy before calling masked_fill_.
    """
    def fn(inp, m, v):
        out = inp * 1.0
        out = out.masked_fill_(m, v)
        return out

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        grad_fn = ms.grad(fn, grad_position=0, sens_param=True)
        return grad_fn(x, mask, value, sens)

    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    jit_fn = jit(fn, backend="ms_backend", jit_level="O0")
    grad_fn = ms.grad(jit_fn, grad_position=0, sens_param=True)
    return grad_fn(x, mask, value, sens)


def _torch_forward_and_grad_input(x_np, mask_np, value, torch_dtype, is_non_contiguous=False):
    """Torch masked_fill_ forward and backward (grad w.r.t. leaf)."""
    if is_non_contiguous:
        leaf = torch.tensor(x_np, dtype=torch_dtype).transpose(0, 1)
        leaf.requires_grad_()
        x = leaf * 1.0
        mask = torch.tensor(mask_np, dtype=torch.bool).transpose(0, 1)
    else:
        leaf = torch.tensor(x_np, dtype=torch_dtype, requires_grad=True)
        x = leaf * 1.0
        mask = torch.tensor(mask_np, dtype=torch.bool)

    y = x.masked_fill_(mask, value)
    dout = torch.randn_like(y)
    y.backward(dout)

    return y.detach().cpu().numpy(), leaf.grad.detach().cpu().numpy(), dout.detach().cpu().numpy()


def _ms_forward_and_grad_input(mode, x_np, mask_np, value, ms_dtype, sens_np=None, is_non_contiguous=False):
    """MindSpore masked_fill_ forward and backward (grad w.r.t. input)."""
    if is_non_contiguous:
        x_fwd = mint.transpose(ms.Tensor(x_np, dtype=ms_dtype), 0, 1)
        mask = mint.transpose(ms.Tensor(mask_np, dtype=ms.bool_), 0, 1)
        x_bwd = mint.transpose(ms.Tensor(x_np, dtype=ms_dtype), 0, 1)
    else:
        x_fwd = ms.Tensor(x_np, dtype=ms_dtype)
        mask = ms.Tensor(mask_np, dtype=ms.bool_)
        x_bwd = ms.Tensor(x_np, dtype=ms_dtype)

    y = _run_ms_forward(mode, x_fwd, mask, value)

    if sens_np is None:
        sens_np = np.random.randn(*y.shape).astype(np.float64 if ms_dtype == ms.float64 else np.float32)

    sens = ms.Tensor(sens_np, dtype=ms_dtype)
    gin = _run_ms_grad_input(mode, x_bwd, mask, value, sens)
    return y.asnumpy(), gin.asnumpy(), sens_np


def _assert_forward_backward_align_torch(mode, x_np, mask_np, value, dtype_pair, is_non_contiguous=False):
    """Assert align with torch (forward + grad(input)), exact match."""
    ms_dtype, torch_dtype = dtype_pair
    torch_y, torch_gx, torch_dout_np = _torch_forward_and_grad_input(
        x_np, mask_np, value, torch_dtype=torch_dtype, is_non_contiguous=is_non_contiguous
    )
    ms_y, ms_gx, _ = _ms_forward_and_grad_input(
        mode, x_np, mask_np, value, ms_dtype=ms_dtype, sens_np=torch_dout_np, is_non_contiguous=is_non_contiguous
    )

    allclose_nparray(torch_y, ms_y)
    allclose_nparray(torch_gx, ms_gx)


# ============================================================================
# Test cases for masked_fill_
# ============================================================================

@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_masked_fill_inplace_basic(mode):
    """
    Feature: basic forward+backward for masked_fill_.
    Description: test masked_fill_ with scalar value; validate output and input gradient.
    Expectation: results match PyTorch implementation with atol=0, rtol=0.
    """
    np.random.seed(0)
    x_np = np.random.randn(2, 3).astype(np.float32)
    mask_np = np.array([[True, False, True], [False, True, False]])
    value = 99.0
    dtype_pair = (ms.float32, torch.float32)

    _assert_forward_backward_align_torch(mode, x_np, mask_np, value, dtype_pair)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype_pair", [(ms.float32, torch.float32), (ms.float64, torch.float64)])
def test_masked_fill_inplace_dtype(mode, dtype_pair):
    """
    Feature: dtype coverage.
    Description: test masked_fill_ with float32/float64.
    Expectation: results match PyTorch implementation with atol=0, rtol=0.
    """
    ms_dtype, _ = dtype_pair
    np.random.seed(1)
    x_np = np.random.randn(2, 3).astype(np.float32)
    if ms_dtype == ms.float64:
        x_np = x_np.astype(np.float64)
    mask_np = np.array([[True, False, True], [False, True, False]])
    value = 99.0

    _assert_forward_backward_align_torch(mode, x_np, mask_np, value, dtype_pair)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_masked_fill_inplace_special_values(mode):
    """
    Feature: special values handling (inf, nan).
    Description: test masked_fill_ with inf/nan values.
    Expectation: results match PyTorch implementation with atol=0, rtol=0.
    """
    np.random.seed(2)
    x_np = np.random.randn(2, 3).astype(np.float32)
    mask_np = np.array([[True, False, True], [False, True, False]])
    dtype_pair = (ms.float32, torch.float32)

    for value in [float("inf"), float("-inf"), float("nan")]:
        _assert_forward_backward_align_torch(mode, x_np, mask_np, value, dtype_pair)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_masked_fill_inplace_non_contiguous(mode):
    """
    Feature: non-contiguous input.
    Description: test masked_fill_ with non-contiguous tensor using mint.transpose.
                 Note: numpy cannot construct non-contiguous input; must use mint.transpose.
    Expectation: results match PyTorch implementation with atol=0, rtol=0.
    """
    np.random.seed(3)
    x_np = np.random.randn(3, 2).astype(np.float32)
    mask_np = np.array([[True, False], [False, True], [True, False]])
    value = 99.0
    dtype_pair = (ms.float32, torch.float32)

    _assert_forward_backward_align_torch(mode, x_np, mask_np, value, dtype_pair, is_non_contiguous=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_masked_fill_inplace_broadcasting(mode):
    """
    Feature: broadcasting support.
    Description: test masked_fill_ with broadcastable mask.
    Expectation: results match PyTorch implementation with atol=0, rtol=0.
    """
    np.random.seed(4)
    x_np = np.random.randn(2, 3, 4).astype(np.float32)
    mask_np = np.array([[True, False, True, False]])
    value = 99.0
    dtype_pair = (ms.float32, torch.float32)

    _assert_forward_backward_align_torch(mode, x_np, mask_np, value, dtype_pair)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_masked_fill_inplace_empty_tensor(mode):
    """
    Feature: empty tensor support.
    Description: test masked_fill_ with empty tensor (batch=0).
    Expectation: results match PyTorch implementation with atol=0, rtol=0.
    """
    x_np = np.empty((0, 3, 4), dtype=np.float32)
    mask_np = np.empty((0, 3, 4), dtype=np.bool_)
    value = 99.0
    dtype_pair = (ms.float32, torch.float32)

    _assert_forward_backward_align_torch(mode, x_np, mask_np, value, dtype_pair)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("ndim", [0, 1, 2, 3, 4, 5, 6, 7, 8])
def test_masked_fill_inplace_dim_coverage(mode, ndim):
    """
    Feature: input dimensionality coverage.
    Description: cover 0D-8D by testing various dimensions.
    Expectation: results match PyTorch implementation with atol=0, rtol=0.
    Note:
        - 0D: scalar tensor, mask is also scalar bool.
        - 1D-8D: regular tensors, mask is chosen to be broadcastable.
    """
    np.random.seed(10 + ndim)
    dtype_pair = (ms.float32, torch.float32)
    value = 99.0

    if ndim == 0:
        x_np = np.array(1.5, dtype=np.float32)
        mask_np = np.array(True, dtype=np.bool_)
        _assert_forward_backward_align_torch(mode, x_np, mask_np, value, dtype_pair)
        return

    if ndim == 1:
        x_np = np.random.randn(4).astype(np.float32)
    elif ndim == 2:
        x_np = np.random.randn(2, 3).astype(np.float32)
    elif ndim == 3:
        x_np = np.random.randn(2, 3, 4).astype(np.float32)
    elif ndim == 4:
        x_np = np.random.randn(1, 2, 3, 4).astype(np.float32)
    elif ndim == 5:
        x_np = np.random.randn(1, 2, 3, 4, 5).astype(np.float32)
    elif ndim == 6:
        x_np = np.random.randn(1, 2, 3, 4, 5, 6).astype(np.float32)
    elif ndim == 7:
        x_np = np.random.randn(1, 2, 3, 4, 5, 6, 7).astype(np.float32)
    else:  # ndim == 8
        x_np = np.random.randn(1, 2, 3, 4, 5, 6, 7, 8).astype(np.float32)

    if x_np.ndim >= 2:
        mask_shape = x_np.shape[-2:]
    else:
        mask_shape = x_np.shape
    mask_np = np.random.randn(*mask_shape) > 0

    _assert_forward_backward_align_torch(mode, x_np, mask_np, value, dtype_pair)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_masked_fill_inplace_vmap(mode, batch_size):
    """
    Feature: vmap support with various batch sizes.
    Description: vmap over batch dimension; apply masked_fill_ per-sample; verify forward+backward.
    Expectation: results match torch on the whole batch with atol=0, rtol=0.
    """
    pytest.skip("Vmap currently not support the side effect op: InplaceMaskedFillScalar.")

    np.random.seed(7)
    value = 99.0

    x_np = np.random.randn(batch_size, 3, 4).astype(np.float32)
    mask_np = np.random.randn(batch_size, 3, 4) > 0

    # Torch reference (avoid inplace on leaf requiring grad)
    torch_leaf = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    torch_x = torch_leaf * 1.0
    torch_mask = torch.tensor(mask_np, dtype=torch.bool)
    torch_y = torch_x.masked_fill_(torch_mask, value)
    torch_dout = torch.randn_like(torch_y)
    torch_y.backward(torch_dout)
    torch_y_np = torch_y.detach().cpu().numpy()
    torch_gx_np = torch_leaf.grad.detach().cpu().numpy()
    torch_dout_np = torch_dout.detach().cpu().numpy()

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_x = ms.Tensor(x_np, dtype=ms.float32)
    ms_mask = ms.Tensor(mask_np, dtype=ms.bool_)

    def masked_fill_inplace_single(x_single, mask_single):
        out = x_single * 1.0
        out = out.masked_fill_(mask_single, value)
        return out

    if mode == "KBK":
        masked_fill_inplace_single = jit(masked_fill_inplace_single, backend="ms_backend", jit_level="O0")

    vmapped_fwd = ms.vmap(masked_fill_inplace_single, in_axes=(0, 0), out_axes=0)
    ms_y = vmapped_fwd(ms_x, ms_mask)

    sens = ms.Tensor(torch_dout_np, dtype=ms.float32)

    def grad_single(x_single, mask_single, sens_single):
        grad_fn = ms.grad(masked_fill_inplace_single, grad_position=0, sens_param=True)
        return grad_fn(x_single, mask_single, sens_single)

    vmapped_bwd = ms.vmap(grad_single, in_axes=(0, 0, 0), out_axes=0)
    ms_gx = vmapped_bwd(ms_x, ms_mask, sens)

    allclose_nparray(torch_y_np, ms_y.asnumpy())
    allclose_nparray(torch_gx_np, ms_gx.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_masked_fill_inplace_dynamic_shape(mode):
    """
    Feature: dynamic shape support.
    Description:
        - KBK: compile once with dynamic batch size and run with different sizes; verify forward+backward.
        - pynative: run with different sizes in eager; verify forward+backward.
    Expectation: results match PyTorch implementation with atol=0, rtol=0.
    """
    value = 99.0

    if mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

        def fn(inp, mask, v):
            out = inp * 1.0
            out = out.masked_fill_(mask, v)
            return out

        dyn_fn = jit(
            fn,
            backend="ms_backend",
            jit_level="O0",
            input_signature=(
                ms.Tensor(shape=[None, 3, 4], dtype=ms.float32),
                ms.Tensor(shape=[None, 3, 4], dtype=ms.bool_),
            ),
        )
        ms_forward = dyn_fn
        ms_backward = ms.grad(dyn_fn, grad_position=0, sens_param=True)
    else:
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

        def ms_forward(inp, mask, v):
            out = inp * 1.0
            out = out.masked_fill_(mask, v)
            return out

        ms_backward = ms.grad(ms_forward, grad_position=0, sens_param=True)

    for n in [2, 5]:
        np.random.seed(100 + n)
        x_np = np.random.randn(n, 3, 4).astype(np.float32)
        mask_np = np.random.randn(n, 3, 4) > 0

        # torch forward+grad(input) (avoid inplace on leaf)
        torch_leaf = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
        torch_x = torch_leaf * 1.0
        torch_mask = torch.tensor(mask_np, dtype=torch.bool)
        torch_y = torch_x.masked_fill_(torch_mask, value)
        torch_dout = torch.randn_like(torch_y)
        torch_y.backward(torch_dout)
        torch_y_np = torch_y.detach().cpu().numpy()
        torch_gx_np = torch_leaf.grad.detach().cpu().numpy()

        # mindspore forward+grad(input)
        ms_x = ms.Tensor(x_np, dtype=ms.float32)
        ms_mask = ms.Tensor(mask_np, dtype=ms.bool_)
        ms_y = ms_forward(ms_x, ms_mask, value)
        ms_sens = ms.Tensor(torch_dout.detach().cpu().numpy(), dtype=ms.float32)
        ms_gx = ms_backward(ms_x, ms_mask, value, ms_sens)

        allclose_nparray(torch_y_np, ms_y.asnumpy())
        allclose_nparray(torch_gx_np, ms_gx.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("value_kind", ["scalar", "tensor_0d"])
def test_masked_fill_inplace_value_forms(mode, value_kind):
    """
    Feature: value parameter forms.
    Description: test masked_fill_ with different `value` types: scalar and 0D tensor.
    Expectation: results (forward and input gradient) match PyTorch implementation with atol=0, rtol=0.
    """
    np.random.seed(11)
    x_np = np.random.randn(2, 3).astype(np.float32)
    mask_np = np.array([[True, False, True], [False, True, False]])

    if value_kind == "scalar":
        torch_value = 3.5
        ms_value = 3.5
    else:
        torch_value = torch.tensor(3.5, dtype=torch.float32)
        ms_value = ms.Tensor(3.5, dtype=ms.float32)

    # torch forward + grad(input)
    torch_leaf = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    torch_x = torch_leaf * 1.0
    torch_mask = torch.tensor(mask_np, dtype=torch.bool)
    torch_y = torch_x.masked_fill_(torch_mask, torch_value)
    torch_dout = torch.randn_like(torch_y)
    torch_y.backward(torch_dout)
    torch_y_np = torch_y.detach().cpu().numpy()
    torch_gx_np = torch_leaf.grad.detach().cpu().numpy()
    torch_dout_np = torch_dout.detach().cpu().numpy()

    # mindspore forward + grad(input)
    def ms_forward(inp, m, v):
        out = inp * 1.0
        out = out.masked_fill_(m, v)
        return out

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        ms_forward = jit(ms_forward, backend="ms_backend", jit_level="O0")

    ms_x = ms.Tensor(x_np, dtype=ms.float32)
    ms_mask = ms.Tensor(mask_np, dtype=ms.bool_)
    ms_y = ms_forward(ms_x, ms_mask, ms_value)

    ms_sens = ms.Tensor(torch_dout_np, dtype=ms.float32)
    grad_fn = ms.grad(ms_forward, grad_position=0, sens_param=True)
    ms_gx = grad_fn(ms_x, ms_mask, ms_value, ms_sens)

    allclose_nparray(torch_y_np, ms_y.asnumpy())
    allclose_nparray(torch_gx_np, ms_gx.asnumpy())
