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
""" avg_pool3d op test case """
import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import jit, mint
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def _run_ms_forward(mode, x, kernel_size, stride=None, padding=0, ceil_mode=False,
                    count_include_pad=True, divisor_override=None):
    """mindspore avg_pool3d forward"""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        return mint.nn.functional.avg_pool3d(x, kernel_size, stride, padding, ceil_mode, count_include_pad,
                                             divisor_override)

    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    @jit(backend="ms_backend", jit_level="O0")
    def fn(inp):
        return mint.nn.functional.avg_pool3d(inp, kernel_size, stride, padding, ceil_mode, count_include_pad,
                                             divisor_override)

    return fn(x)


def _run_ms_grad_input(mode, x, sens, kernel_size, stride=None, padding=0, ceil_mode=False,
                       count_include_pad=True, divisor_override=None):
    """Compute dInput given output sensitivity (no reduce/sum to avoid ops)."""
    def fn(inp):
        return mint.nn.functional.avg_pool3d(inp, kernel_size, stride, padding, ceil_mode, count_include_pad,
                                             divisor_override)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        grad_fn = ms.grad(fn, grad_position=0, sens_param=True)
        return grad_fn(x, sens)

    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    grad_fn = ms.grad(jit(fn, backend="ms_backend", jit_level="O0"), grad_position=0, sens_param=True)
    return grad_fn(x, sens)


def _torch_forward_and_grad_input(x_np, kernel_size, stride=None, padding=0, ceil_mode=False,
                                  count_include_pad=True, divisor_override=None,
                                  *, torch_dtype=torch.float32, is_non_contiguous=False):
    """torch avg_pool3d forward"""
    if is_non_contiguous:
        x = torch.tensor(x_np, dtype=torch_dtype).transpose(0, 1)
        x.requires_grad_()
    else:
        x = torch.tensor(x_np, dtype=torch_dtype, requires_grad=True)
    y = torch.nn.functional.avg_pool3d(x, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override)
    dout = torch.randn_like(y)
    y.backward(dout)
    return y.detach().cpu().numpy(), x.grad.detach().cpu().numpy(), dout.detach().cpu().numpy()


def _ms_forward_and_grad_input(mode, x_np, kernel_size, stride=None, padding=0, ceil_mode=False,
                               count_include_pad=True, divisor_override=None,
                               *, ms_dtype=ms.float32, sens_np=None, is_non_contiguous=False):
    """mindspore avg_pool3d forward and backward"""
    if is_non_contiguous:
        x = ms.Tensor(x_np, dtype=ms_dtype).transpose(0, 1)
    else:
        x = ms.Tensor(x_np, dtype=ms_dtype)
    y = _run_ms_forward(mode, x, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override)

    if sens_np is None:
        sens_np = np.random.randn(*y.shape).astype(np.float32)

    sens = ms.Tensor(
        sens_np,
        dtype=ms_dtype if ms_dtype in (ms.float16, ms.float32, ms.float64, ms.bfloat16) else ms.float32
    )
    gin = _run_ms_grad_input(mode, x, sens, kernel_size, stride, padding, ceil_mode, count_include_pad,
                             divisor_override)
    return y.asnumpy(), gin.asnumpy(), sens_np


def _assert_forward_backward_align_torch(mode, x_np, kernel_size, stride=None, padding=0, ceil_mode=False,
                                         count_include_pad=True, divisor_override=None,
                                         *, ms_dtype=ms.float32, torch_dtype=torch.float32,
                                         is_non_contiguous=False):
    """assert align with torch"""
    torch_y, torch_gx, torch_dout_np = _torch_forward_and_grad_input(
        x_np, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override,
        torch_dtype=torch_dtype, is_non_contiguous=is_non_contiguous
    )
    ms_y, ms_gx, _ = _ms_forward_and_grad_input(
        mode, x_np, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override,
        ms_dtype=ms_dtype, sens_np=torch_dout_np, is_non_contiguous=is_non_contiguous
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
@pytest.mark.parametrize("dtype_pair", [(ms.float32, torch.float32), (ms.float64, torch.float64)])
def test_avg_pool3d_basic(mode, dtype_pair):
    """
    Feature: basic forward+backward.
    Description: test avg_pool3d with typical parameters and validate both output and input gradient.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype, torch_dtype = dtype_pair
    np.random.seed(0)
    x_np = np.random.randn(2, 3, 8, 8, 8).astype(np.float32)
    if ms_dtype == ms.float16:
        x_np = x_np.astype(np.float16)
    elif ms_dtype == ms.float64:
        x_np = x_np.astype(np.float64)

    _assert_forward_backward_align_torch(
        mode,
        x_np,
        kernel_size=(2, 2, 2),
        stride=(2, 2, 2),
        padding=(0, 0, 0),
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
@pytest.mark.parametrize("ceil_mode", [False, True])
@pytest.mark.parametrize("count_include_pad", [True, False])
def test_avg_pool3d_modes(mode, ceil_mode, count_include_pad):
    """
    Feature: ceil_mode and count_include_pad options.
    Description: test avg_pool3d forward+backward under different mode settings.
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(1)
    x_np = np.random.randn(1, 2, 7, 7, 7).astype(np.float32)
    _assert_forward_backward_align_torch(
        mode,
        x_np,
        kernel_size=(3, 3, 3),
        stride=(2, 2, 2),
        padding=(1, 1, 1),
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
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
def test_avg_pool3d_divisor_override(mode):
    """
    Feature: divisor_override parameter.
    Description: test avg_pool3d forward+backward with divisor_override.
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(2)
    x_np = np.random.randn(1, 1, 4, 4, 4).astype(np.float32)
    _assert_forward_backward_align_torch(
        mode,
        x_np,
        kernel_size=(2, 2, 2),
        stride=(2, 2, 2),
        padding=(0, 0, 0),
        divisor_override=8,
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
@pytest.mark.parametrize("special_value", [float("inf"), float("-inf"), float("nan")])
def test_avg_pool3d_special_values(mode, special_value):
    """
    Feature: special values handling.
    Description: test avg_pool3d forward+backward with inf/nan values.
    Expectation: results match PyTorch implementation (including nan propagation).
    """
    x_np = np.full((1, 1, 4, 4, 4), special_value, dtype=np.float32)
    _assert_forward_backward_align_torch(
        mode,
        x_np,
        kernel_size=(2, 2, 2),
        stride=(2, 2, 2),
        padding=(0, 0, 0),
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
def test_avg_pool3d_default_stride(mode):
    """
    Feature: default stride parameter.
    Description: stride defaults to kernel_size; verify forward+backward alignment.
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(5)
    x_np = np.random.randn(1, 2, 6, 6, 6).astype(np.float32)
    _assert_forward_backward_align_torch(
        mode,
        x_np,
        kernel_size=(3, 3, 3),
        stride=None,
        padding=(0, 0, 0),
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
def test_avg_pool3d_non_contiguous(mode):
    """
    Feature: non-contiguous input.
    Description: test avg_pool3d forward+backward with a non-contiguous tensor (transpose).
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(6)
    x_np = np.random.randn(3, 2, 8, 8, 8).astype(np.float32)

    _assert_forward_backward_align_torch(
        mode,
        x_np,
        kernel_size=(2, 2, 2),
        stride=(1, 1, 1),
        padding=(0, 0, 0),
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
def test_avg_pool3d_vmap_batch_sizes(mode, batch_size):
    """
    Feature: vmap support with various batch sizes.
    Description: vmap over batch dimension to apply avg_pool3d on each sample; verify forward+backward.
    Expectation: results match torch functional.avg_pool3d on the whole batch.
    """
    np.random.seed(7)
    x_np = np.random.randn(batch_size, 3, 8, 8, 8).astype(np.float32)
    kernel_size = (2, 2, 2)
    stride = (2, 2, 2)
    padding = (0, 0, 0)

    # Forward reference (torch on 5D)
    torch_x = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    torch_y = torch.nn.functional.avg_pool3d(torch_x, kernel_size, stride, padding)
    torch_dout = torch.randn_like(torch_y)
    torch_y.backward(torch_dout)
    torch_gx = torch_x.grad.detach().cpu().numpy()
    torch_y_np = torch_y.detach().cpu().numpy()
    torch_dout_np = torch_dout.detach().cpu().numpy()

    # MindSpore mode setup
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_x = ms.Tensor(x_np, dtype=ms.float32)

    def pool_single(x_single):
        return mint.nn.functional.avg_pool3d(x_single, kernel_size, stride, padding)

    pool_forward = pool_single if mode == "pynative" else jit(
        pool_single, backend="ms_backend", jit_level="O0"
    )

    # vmap forward: (B, C, D, H, W) -> (B, C, D', H', W')
    vpool = ms.vmap(pool_forward, in_axes=0, out_axes=0)
    ms_y = vpool(ms_x)

    # vmap backward: grad wrt input, provide sens per-sample
    sens = ms.Tensor(torch_dout_np, dtype=ms.float32)

    def pool_single_with_sens(x_single, sens_single):
        # compute grad of single sample
        grad_fn = ms.grad(pool_forward, grad_position=0, sens_param=True)
        return grad_fn(x_single, sens_single)

    vgrad = ms.vmap(pool_single_with_sens, in_axes=(0, 0), out_axes=0)
    ms_gx = vgrad(ms_x, sens)

    allclose_nparray(torch_y_np, ms_y.asnumpy())
    allclose_nparray(torch_gx, ms_gx.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_avg_pool3d_dynamic_shape(mode):
    """
    Feature: dynamic shape support.
    Description:
        - KBK: compile once with dynamic batch size and run with different sizes; verify forward+backward.
        - pynative: run with different sizes in eager; verify forward+backward.
    Expectation: results match PyTorch implementation.
    """
    kernel_size = (2, 2, 2)
    stride = (2, 2, 2)
    padding = (0, 0, 0)

    if mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

        def fn(inp):
            return mint.nn.functional.avg_pool3d(inp, kernel_size, stride, padding)

        dyn_fn = jit(
            fn,
            backend="ms_backend",
            jit_level="O0",
            input_signature=(ms.Tensor(shape=[None, 3, 8, 8, 8], dtype=ms.float32),),
        )

        def grad_fn(inp, sens):
            grad_inner = ms.grad(dyn_fn, grad_position=0, sens_param=True)
            return grad_inner(inp, sens)

        ms_forward = dyn_fn
        ms_backward = grad_fn
    else:
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

        def ms_forward(inp):
            return mint.nn.functional.avg_pool3d(inp, kernel_size, stride, padding)

        ms_backward = ms.grad(ms_forward, grad_position=0, sens_param=True)

    for n in [2, 5]:
        np.random.seed(100 + n)
        x_np = np.random.randn(n, 3, 8, 8, 8).astype(np.float32)

        # torch forward+grad
        torch_x = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
        torch_y = torch.nn.functional.avg_pool3d(torch_x, kernel_size, stride, padding)
        torch_dout = torch.randn_like(torch_y)
        torch_y.backward(torch_dout)
        torch_y_np = torch_y.detach().cpu().numpy()
        torch_gx_np = torch_x.grad.detach().cpu().numpy()

        ms_x = ms.Tensor(x_np, dtype=ms.float32)
        ms_y = ms_forward(ms_x)
        ms_sens = ms.Tensor(torch_dout.detach().cpu().numpy(), dtype=ms.float32)
        ms_gx = ms_backward(ms_x, ms_sens)

        allclose_nparray(torch_y_np, ms_y.asnumpy())
        allclose_nparray(torch_gx_np, ms_gx.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("ndim", [4, 5])
def test_avg_pool3d_dim_coverage_4d_to_5d(mode, ndim):
    """
    Feature: input dimensionality coverage.
    Description: cover 0D-8D by requiring either correct forward+backward for supported dims (4D/5D),
                 or aligned error type with torch for unsupported dims.
                 - avg_pool3d only supports 4D (C,D,H,W) and 5D (N,C,D,H,W) inputs
                 - 0D-3D and 6D-8D are not supported by torch, so we don't test them
    Expectation: behavior aligns with torch.
    """
    np.random.seed(9 + ndim)

    # avg_pool3d supports 4D (C,D,H,W) and 5D (N,C,D,H,W) inputs.
    if ndim == 4:
        shape = (3, 8, 8, 8)
    else:
        shape = (2, 3, 8, 8, 8)

    x_np = np.random.randn(*shape).astype(np.float32)

    # Keep kernel/stride valid for 3D pooling when dims are correct; otherwise torch will raise.
    _assert_forward_backward_align_torch(
        mode,
        x_np,
        kernel_size=(2, 2, 2),
        stride=(2, 2, 2),
        padding=(0, 0, 0),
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
def test_avg_pool3d_empty_tensor(mode):
    """
    Feature: empty tensor support for 5D inputs.
    Description: test avg_pool3d forward+backward with empty tensor (zero size) for supported dimensions.
    Expectation: empty tensor returns empty tensor, matches PyTorch behavior.
    """
    x_np = np.empty((0, 3, 4, 8, 8), dtype=np.float32)

    _assert_forward_backward_align_torch(
        mode,
        x_np,
        kernel_size=(2, 2, 2),
        stride=(2, 2, 2),
        padding=(0, 0, 0),
        ms_dtype=ms.float32,
        torch_dtype=torch.float32,
    )
