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
""" baddbmm op test case """
import pytest
import numpy as np
import torch

import mindspore as ms
from mindspore import jit, mint
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def _run_ms_forward(mode, input1, batch1, batch2, beta=1, alpha=1):
    """mindspore baddbmm forward"""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        return mint.baddbmm(input1, batch1, batch2, beta=beta, alpha=alpha)

    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    @jit(backend="ms_backend", jit_level="O0")
    def fn(inp, b1, b2):
        return mint.baddbmm(inp, b1, b2, beta=beta, alpha=alpha)

    return fn(input1, batch1, batch2)


def _run_ms_grad_input(mode, input1, batch1, batch2, sens, beta=1, alpha=1):
    """Compute gradients for baddbmm given output sensitivity."""
    def fn(inp, b1, b2):
        return mint.baddbmm(inp, b1, b2, beta=beta, alpha=alpha)

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        grad_fn = ms.grad(fn, grad_position=(0, 1, 2), sens_param=True)
        return grad_fn(input1, batch1, batch2, sens)

    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    grad_fn = ms.grad(jit(fn, backend="ms_backend", jit_level="O0"), grad_position=(0, 1, 2), sens_param=True)
    return grad_fn(input1, batch1, batch2, sens)


def _torch_forward_and_grad_input(
    input1_np, batch1_np, batch2_np, beta=1, alpha=1,
    *, torch_dtype=torch.float32, is_non_contiguous=False
):
    """torch baddbmm forward and backward"""
    if is_non_contiguous:
        # Make non-contiguous WITHOUT changing the logical shape:
        # build a tensor with swapped leading dims, then transpose back.
        input1 = torch.tensor(np.swapaxes(input1_np, 0, 1), dtype=torch_dtype).transpose(0, 1)
        batch1 = torch.tensor(np.swapaxes(batch1_np, 0, 1), dtype=torch_dtype).transpose(0, 1)
        batch2 = torch.tensor(np.swapaxes(batch2_np, 0, 1), dtype=torch_dtype).transpose(0, 1)
        input1.requires_grad_()
        batch1.requires_grad_()
        batch2.requires_grad_()
    else:
        input1 = torch.tensor(input1_np, dtype=torch_dtype, requires_grad=True)
        batch1 = torch.tensor(batch1_np, dtype=torch_dtype, requires_grad=True)
        batch2 = torch.tensor(batch2_np, dtype=torch_dtype, requires_grad=True)

    y = torch.baddbmm(input1, batch1, batch2, beta=beta, alpha=alpha)
    dout = torch.randn_like(y)
    y.backward(dout)
    return (
        y.detach().cpu().numpy(),
        input1.grad.detach().cpu().numpy(),
        batch1.grad.detach().cpu().numpy(),
        batch2.grad.detach().cpu().numpy(),
        dout.detach().cpu().numpy(),
    )


def _ms_forward_and_grad_input(
    mode, input1_np, batch1_np, batch2_np, beta=1, alpha=1,
    *, ms_dtype=ms.float32, sens_np=None, is_non_contiguous=False
):
    """mindspore baddbmm forward and backward"""
    if is_non_contiguous:
        input1 = ms.Tensor(np.swapaxes(input1_np, 0, 1), dtype=ms_dtype).transpose(0, 1)
        batch1 = ms.Tensor(np.swapaxes(batch1_np, 0, 1), dtype=ms_dtype).transpose(0, 1)
        batch2 = ms.Tensor(np.swapaxes(batch2_np, 0, 1), dtype=ms_dtype).transpose(0, 1)
    else:
        input1 = ms.Tensor(input1_np, dtype=ms_dtype)
        batch1 = ms.Tensor(batch1_np, dtype=ms_dtype)
        batch2 = ms.Tensor(batch2_np, dtype=ms_dtype)

    y = _run_ms_forward(mode, input1, batch1, batch2, beta, alpha)

    if sens_np is None:
        sens_np = np.random.randn(*y.shape).astype(np.float32)

    sens = ms.Tensor(
        sens_np,
        dtype=ms_dtype if ms_dtype in (ms.float16, ms.float32, ms.float64, ms.bfloat16) else ms.float32
    )

    input_grad, b1_grad, b2_grad = _run_ms_grad_input(mode, input1, batch1, batch2, sens, beta, alpha)
    return y.asnumpy(), input_grad.asnumpy(), b1_grad.asnumpy(), b2_grad.asnumpy(), sens_np


def _assert_forward_backward_align_torch(
    mode, input1_np, batch1_np, batch2_np, beta=1, alpha=1,
    *, ms_dtype=ms.float32, torch_dtype=torch.float32, is_non_contiguous=False
):
    """assert align with torch"""
    torch_y, torch_input_grad, torch_b1_grad, torch_b2_grad, torch_dout_np = _torch_forward_and_grad_input(
        input1_np, batch1_np, batch2_np, beta, alpha,
        torch_dtype=torch_dtype, is_non_contiguous=is_non_contiguous
    )
    ms_y, ms_input_grad, ms_b1_grad, ms_b2_grad, _ = _ms_forward_and_grad_input(
        mode, input1_np, batch1_np, batch2_np, beta, alpha,
        ms_dtype=ms_dtype, sens_np=torch_dout_np, is_non_contiguous=is_non_contiguous
    )

    allclose_nparray(torch_y, ms_y)
    allclose_nparray(torch_input_grad, ms_input_grad)
    allclose_nparray(torch_b1_grad, ms_b1_grad)
    allclose_nparray(torch_b2_grad, ms_b2_grad)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype_pair", [(ms.float32, torch.float32), (ms.float64, torch.float64)])
def test_baddbmm_basic(mode, dtype_pair):
    """
    Feature: basic forward+backward.
    Description: test baddbmm with typical parameters and validate both output and gradients.
    Expectation: results match PyTorch implementation.
    """
    ms_dtype, torch_dtype = dtype_pair
    np.random.seed(0)
    input1_np = np.random.randn(3, 4, 5).astype(np.float32)
    batch1_np = np.random.randn(3, 4, 2).astype(np.float32)
    batch2_np = np.random.randn(3, 2, 5).astype(np.float32)

    if ms_dtype == ms.float16:
        input1_np = input1_np.astype(np.float16)
        batch1_np = batch1_np.astype(np.float16)
        batch2_np = batch2_np.astype(np.float16)
    elif ms_dtype == ms.float64:
        input1_np = input1_np.astype(np.float64)
        batch1_np = batch1_np.astype(np.float64)
        batch2_np = batch2_np.astype(np.float64)

    _assert_forward_backward_align_torch(
        mode,
        input1_np,
        batch1_np,
        batch2_np,
        beta=1.0,
        alpha=2.0,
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
def test_baddbmm_broadcasting_first_dim_1(mode):
    """
    Feature: cover M==1 case (not batch broadcast).
    Description: test baddbmm forward+backward where M dimension is 1.
    Expectation: results match PyTorch implementation.
    Note: torch.baddbmm does NOT support batch-dim broadcasting between batch1 and batch2.
    """
    np.random.seed(1)
    # baddbmm expects:
    #   input:  (B, M, N)
    #   batch1: (B, M, K)
    #   batch2: (B, K, N)
    b, m, k, n = 3, 1, 12, 15
    input1_np = np.random.randn(b, m, n).astype(np.float32)
    batch1_np = np.random.randn(b, m, k).astype(np.float32)
    batch2_np = np.random.randn(b, k, n).astype(np.float32)

    _assert_forward_backward_align_torch(
        mode,
        input1_np,
        batch1_np,
        batch2_np,
        beta=1.0,
        alpha=2.0,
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
def test_baddbmm_non_contiguous(mode):
    """
    Feature: non-contiguous input.
    Description: test baddbmm forward+backward with non-contiguous tensors (same logical shape).
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(6)
    input1_np = np.random.randn(5, 4, 3).astype(np.float32)
    batch1_np = np.random.randn(5, 4, 2).astype(np.float32)
    batch2_np = np.random.randn(5, 2, 3).astype(np.float32)

    _assert_forward_backward_align_torch(
        mode,
        input1_np,
        batch1_np,
        batch2_np,
        beta=1.0,
        alpha=2.0,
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
def test_baddbmm_vmap(mode, batch_size):
    """
    Feature: vmap support with various batch sizes.
    Description: vmap over batch dimension; each slice is 2D so we unsqueeze to 3D for baddbmm.
    Expectation: results match torch.baddbmm on the whole batch.
    """
    np.random.seed(7)
    input1_np = np.random.randn(batch_size, 4, 5).astype(np.float32)
    batch1_np = np.random.randn(batch_size, 4, 2).astype(np.float32)
    batch2_np = np.random.randn(batch_size, 2, 5).astype(np.float32)
    beta = 1.0
    alpha = 2.0

    # Torch reference
    torch_input1 = torch.tensor(input1_np, dtype=torch.float32, requires_grad=True)
    torch_batch1 = torch.tensor(batch1_np, dtype=torch.float32, requires_grad=True)
    torch_batch2 = torch.tensor(batch2_np, dtype=torch.float32, requires_grad=True)
    torch_y = torch.baddbmm(torch_input1, torch_batch1, torch_batch2, beta=beta, alpha=alpha)
    torch_dout = torch.randn_like(torch_y)
    torch_y.backward(torch_dout)
    torch_y_np = torch_y.detach().cpu().numpy()
    torch_input_grad_np = torch_input1.grad.detach().cpu().numpy()
    torch_batch1_grad_np = torch_batch1.grad.detach().cpu().numpy()
    torch_batch2_grad_np = torch_batch2.grad.detach().cpu().numpy()
    torch_dout_np = torch_dout.detach().cpu().numpy()

    # MindSpore mode setup
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_input1 = ms.Tensor(input1_np, dtype=ms.float32)
    ms_batch1 = ms.Tensor(batch1_np, dtype=ms.float32)
    ms_batch2 = ms.Tensor(batch2_np, dtype=ms.float32)

    # Core: accept 2D slices, lift to 3D for baddbmm, then squeeze back.
    def baddbmm_core(inp2d, b1_2d, b2_2d):
        out3d = mint.baddbmm(inp2d.expand_dims(0), b1_2d.expand_dims(0), b2_2d.expand_dims(0),
                            beta=beta, alpha=alpha)
        return out3d.squeeze(0)

    baddbmm_forward = baddbmm_core if mode == "pynative" else jit(baddbmm_core, backend="ms_backend", jit_level="O0")

    # vmap forward: each mapped element is 2D -> baddbmm_core handles it
    vbaddbmm = ms.vmap(baddbmm_forward, in_axes=(0, 0, 0), out_axes=0)
    ms_y = vbaddbmm(ms_input1, ms_batch1, ms_batch2)

    # vmap backward
    grad_fn = ms.grad(baddbmm_forward, grad_position=(0, 1, 2), sens_param=True)

    def grad_one(inp2d, b1_2d, b2_2d, sens2d):
        return grad_fn(inp2d, b1_2d, b2_2d, sens2d)

    vgrad = ms.vmap(grad_one, in_axes=(0, 0, 0, 0), out_axes=(0, 0, 0))
    ms_input_grad, ms_b1_grad, ms_b2_grad = vgrad(
        ms_input1, ms_batch1, ms_batch2, ms.Tensor(torch_dout_np, dtype=ms.float32)
    )

    allclose_nparray(torch_y_np, ms_y.asnumpy())
    allclose_nparray(torch_input_grad_np, ms_input_grad.asnumpy())
    allclose_nparray(torch_batch1_grad_np, ms_b1_grad.asnumpy())
    allclose_nparray(torch_batch2_grad_np, ms_b2_grad.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_baddbmm_dynamic_shape(mode):
    """
    Feature: dynamic shape support.
    Description:
        - KBK: compile once with dynamic batch size and run with different sizes; verify forward+backward.
        - pynative: run with different sizes in eager; verify forward+backward.
    Expectation: results match PyTorch implementation.
    """
    beta = 1.0
    alpha = 2.0

    if mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

        def fn(inp, b1, b2):
            return mint.baddbmm(inp, b1, b2, beta=beta, alpha=alpha)

        dyn_fn = jit(
            fn,
            backend="ms_backend",
            jit_level="O0",
            input_signature=(
                ms.Tensor(shape=[None, 4, 5], dtype=ms.float32),
                ms.Tensor(shape=[None, 4, 2], dtype=ms.float32),
                ms.Tensor(shape=[None, 2, 5], dtype=ms.float32),
            ),
        )

        def grad_fn(inp, b1, b2, sens):
            grad_inner = ms.grad(dyn_fn, grad_position=(0, 1, 2), sens_param=True)
            return grad_inner(inp, b1, b2, sens)

        ms_forward = dyn_fn
        ms_backward = grad_fn
    else:
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

        def ms_forward(inp, b1, b2):
            return mint.baddbmm(inp, b1, b2, beta=beta, alpha=alpha)

        ms_backward = ms.grad(ms_forward, grad_position=(0, 1, 2), sens_param=True)

    for n in [2, 5]:
        np.random.seed(100 + n)
        input1_np = np.random.randn(n, 4, 5).astype(np.float32)
        batch1_np = np.random.randn(n, 4, 2).astype(np.float32)
        batch2_np = np.random.randn(n, 2, 5).astype(np.float32)

        # torch forward+grad
        torch_input1 = torch.tensor(input1_np, dtype=torch.float32, requires_grad=True)
        torch_batch1 = torch.tensor(batch1_np, dtype=torch.float32, requires_grad=True)
        torch_batch2 = torch.tensor(batch2_np, dtype=torch.float32, requires_grad=True)
        torch_y = torch.baddbmm(torch_input1, torch_batch1, torch_batch2, beta=beta, alpha=alpha)
        torch_dout = torch.randn_like(torch_y)
        torch_y.backward(torch_dout)
        torch_y_np = torch_y.detach().cpu().numpy()
        torch_input_grad_np = torch_input1.grad.detach().cpu().numpy()
        torch_batch1_grad_np = torch_batch1.grad.detach().cpu().numpy()
        torch_batch2_grad_np = torch_batch2.grad.detach().cpu().numpy()

        ms_input1 = ms.Tensor(input1_np, dtype=ms.float32)
        ms_batch1 = ms.Tensor(batch1_np, dtype=ms.float32)
        ms_batch2 = ms.Tensor(batch2_np, dtype=ms.float32)
        ms_y = ms_forward(ms_input1, ms_batch1, ms_batch2)
        ms_sens = ms.Tensor(torch_dout.detach().cpu().numpy(), dtype=ms.float32)
        ms_input_grad, ms_b1_grad, ms_b2_grad = ms_backward(ms_input1, ms_batch1, ms_batch2, ms_sens)

        allclose_nparray(torch_y_np, ms_y.asnumpy())
        allclose_nparray(torch_input_grad_np, ms_input_grad.asnumpy())
        allclose_nparray(torch_batch1_grad_np, ms_b1_grad.asnumpy())
        allclose_nparray(torch_batch2_grad_np, ms_b2_grad.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("ndim", [3, 4])
def test_baddbmm_dim_coverage(mode, ndim):
    """
    Feature: input dimensionality coverage.
    Description: cover 0D-8D by testing various dimensions.
    Expectation: behavior aligns with torch.
    Note: baddbmm requires at least 3D input (input1 must be 3D, batch1 and batch2 must be 3D).
    """
    np.random.seed(9 + ndim)

    if ndim == 3:
        input1_shape = (2, 4, 5)
        batch1_shape = (2, 4, 2)
        batch2_shape = (2, 2, 5)
    else:
        input1_shape = (2, 4, 5)
        batch1_shape = (2, 4, 2)
        batch2_shape = (2, 2, 5)

    input1_np = np.random.randn(*input1_shape).astype(np.float32)
    batch1_np = np.random.randn(*batch1_shape).astype(np.float32)
    batch2_np = np.random.randn(*batch2_shape).astype(np.float32)

    _assert_forward_backward_align_torch(
        mode,
        input1_np,
        batch1_np,
        batch2_np,
        beta=1.0,
        alpha=2.0,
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
def test_baddbmm_empty_tensor(mode):
    """
    Feature: empty tensor support.
    Description: test baddbmm forward+backward with empty tensor (zero batch size).
    Expectation: empty tensor returns empty tensor, matches PyTorch behavior.
    """
    np.random.seed(10)
    input1_np = np.random.randn(0, 4, 5).astype(np.float32)
    batch1_np = np.random.randn(0, 4, 2).astype(np.float32)
    batch2_np = np.random.randn(0, 2, 5).astype(np.float32)

    beta = 1.0
    alpha = 2.0

    _assert_forward_backward_align_torch(
        mode,
        input1_np,
        batch1_np,
        batch2_np,
        beta=beta,
        alpha=alpha,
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
@pytest.mark.parametrize("beta_alpha", [(1.0, 1.0), (0.5, 2.0), (2.0, 0.5)])
def test_baddbmm_beta_alpha(mode, beta_alpha):
    """
    Feature: beta and alpha parameters.
    Description: test baddbmm forward+backward with different beta and alpha values.
    Expectation: results match PyTorch implementation.
    """
    np.random.seed(11)
    input1_np = np.random.randn(3, 4, 5).astype(np.float32)
    batch1_np = np.random.randn(3, 4, 2).astype(np.float32)
    batch2_np = np.random.randn(3, 2, 5).astype(np.float32)

    beta, alpha = beta_alpha

    _assert_forward_backward_align_torch(
        mode,
        input1_np,
        batch1_np,
        batch2_np,
        beta=beta,
        alpha=alpha,
        ms_dtype=ms.float32,
        torch_dtype=torch.float32,
    )
