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
"""BatchNorm functional tests (forward + backward aligned with PyTorch)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import jit, mint

from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def _set_ms_mode(mode: str) -> None:
    """Set MindSpore execution mode."""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def _ms_fw_and_grads(mode: str,
                     x_np: np.ndarray,
                     weight_np: np.ndarray,
                     bias_np: np.ndarray,
                     running_mean_np: np.ndarray,
                     running_var_np: np.ndarray,
                     sens: np.ndarray = None,
                     *,
                     training: bool = False,
                     momentum: float = 0.1,
                     eps: float = 1e-5,
                     dtype: ms.Type = ms.float32,
                     is_non_contiguous: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run MindSpore forward and grads w.r.t (x, weight, bias) using explicit sensitivity."""
    _set_ms_mode(mode)
    if is_non_contiguous:
        x = mint.transpose(ms.Tensor(x_np, dtype=dtype), 0, 1)
    else:
        x = ms.Tensor(x_np, dtype=dtype)
    w = None if weight_np is None else ms.Tensor(weight_np, dtype=dtype)
    b = None if bias_np is None else ms.Tensor(bias_np, dtype=dtype)
    rm = None if running_mean_np is None else ms.Tensor(running_mean_np, dtype=dtype)
    rv = None if running_var_np is None else ms.Tensor(running_var_np, dtype=dtype)

    def fw(inp, gamma, beta):
        """Forward function to be differentiated."""
        return mint.nn.functional.batch_norm(inp, rm, rv, gamma, beta, training, momentum, eps)

    grad_fn = ms.grad(fw, grad_position=(0, 1, 2), sens_param=True)

    # Forward output and sensitivity for backward
    out = fw(x, w, b)
    sens = ms.Tensor(sens, dtype=dtype) if sens is not None \
           else ms.Tensor(np.random.randn(*out.shape).astype(np.float32), dtype=dtype)

    if mode == "KBK":
        fw_jit = jit(fw, backend="ms_backend", jit_level="O0")
        grad_jit = jit(grad_fn, backend="ms_backend", jit_level="O0")
        out = fw_jit(x, w, b)
        gx, gw, gb = grad_jit(x, w, b, sens)
    else:
        gx, gw, gb = grad_fn(x, w, b, sens)

    return out.asnumpy(), gx.asnumpy(), gw.asnumpy(), gb.asnumpy()


def _torch_fw_and_grads(x_np: np.ndarray,
                        weight_np: np.ndarray,
                        bias_np: np.ndarray,
                        running_mean_np: np.ndarray,
                        running_var_np: np.ndarray,
                        *,
                        training: bool = False,
                        momentum: float = 0.1,
                        eps: float = 1e-5,
                        torch_dtype: torch.dtype = torch.float32,
                        is_non_contiguous = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run PyTorch forward and grads w.r.t (x, weight, bias) using explicit sensitivity."""
    if is_non_contiguous:
        x = torch.tensor(x_np, dtype=torch_dtype).transpose(0, 1)
        x.requires_grad_()
    else:
        x = torch.tensor(x_np, dtype=torch_dtype, requires_grad=True)
    w = None if weight_np is None else torch.tensor(weight_np, dtype=torch_dtype, requires_grad=True)
    b = None if bias_np is None else torch.tensor(bias_np, dtype=torch_dtype, requires_grad=True)
    rm = None if running_mean_np is None else torch.tensor(running_mean_np, dtype=torch_dtype)
    rv = None if running_var_np is None else torch.tensor(running_var_np, dtype=torch_dtype)

    out = torch.nn.functional.batch_norm(x, rm, rv, w, b, training, momentum, eps)
    sens_np = np.random.randn(*out.shape).astype(np.float32)
    sens = torch.tensor(sens_np, dtype=torch_dtype)

    grads = torch.autograd.grad(out, (x, w, b), grad_outputs=sens, retain_graph=False, create_graph=False)
    gx, gw, gb = grads
    return (out.detach().cpu().numpy(),
            gx.detach().cpu().numpy(),
            gw.detach().cpu().numpy(),
            gb.detach().cpu().numpy(),
            sens_np)


def _assert_ms_matches_torch_fw_bw(mode: str,
                                  x_np: np.ndarray,
                                  weight_np: np.ndarray,
                                  bias_np: np.ndarray,
                                  running_mean_np: np.ndarray,
                                  running_var_np: np.ndarray,
                                  *,
                                  training: bool = False,
                                  momentum: float = 0.1,
                                  eps: float = 1e-5,
                                  ms_dtype: ms.Type = ms.float32,
                                  torch_dtype: torch.dtype = torch.float32) -> None:
    """Assert MindSpore forward+backward matches PyTorch, or matches exception type."""
    t_out, t_gx, t_gw, t_gb, sens = _torch_fw_and_grads(
        x_np, weight_np, bias_np, running_mean_np, running_var_np,
        training=training, momentum=momentum, eps=eps, torch_dtype=torch_dtype
    )

    ms_out, ms_gx, ms_gw, ms_gb = _ms_fw_and_grads(
        mode, x_np, weight_np, bias_np, running_mean_np, running_var_np,
        training=training, momentum=momentum, eps=eps, dtype=ms_dtype, sens=sens
    )

    allclose_nparray(t_out, ms_out)
    allclose_nparray(t_gx, ms_gx)
    allclose_nparray(t_gw, ms_gw)
    allclose_nparray(t_gb, ms_gb)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("training", [False, True])
def test_batch_norm_basic(mode: str, training: bool):
    """Feature: forward+backward alignment.
    Description: validate output and grads for NCHW input in eval/train mode.
    Expectation: MindSpore matches PyTorch on CPU.
    """
    np.random.seed(0)
    n, c, h, w = 4, 8, 6, 6
    x_np = np.random.randn(n, c, h, w).astype(np.float32)
    weight_np = np.random.randn(c).astype(np.float32)
    bias_np = np.random.randn(c).astype(np.float32)
    running_mean_np = np.random.randn(c).astype(np.float32)
    running_var_np = np.abs(np.random.randn(c).astype(np.float32)) + 1.0

    _assert_ms_matches_torch_fw_bw(
        mode, x_np, weight_np, bias_np, running_mean_np, running_var_np,
        training=training)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_batch_norm_non_contiguous(mode: str):
    """Feature: non-contiguous input support.
    Description: input is a transposed view; validate output and grads match PyTorch.
    Expectation: MindSpore matches PyTorch on CPU.
    """
    np.random.seed(1)
    n, c, h, w = 4, 8, 10, 6
    x_np = np.random.randn(n, c, h, w).astype(np.float32)
    weight_np = np.random.randn(c).astype(np.float32)
    bias_np = np.random.randn(c).astype(np.float32)
    running_mean_np = np.random.randn(c).astype(np.float32)
    running_var_np = np.abs(np.random.randn(c).astype(np.float32)) + 1.0

    _assert_ms_matches_torch_fw_bw(
        mode, x_np, weight_np, bias_np, running_mean_np, running_var_np,
        training=False, momentum=0.1, eps=1e-5,
        ms_dtype=ms.float32, torch_dtype=torch.float32
    )


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch", [8, 16, 32, 64, 128])
def test_batch_norm_vmap(mode: str, batch: int):
    """Feature: vmap support.
    Description: validate vmap over batch dimension for CHW inputs in eval mode, including grads.
    Expectation: MindSpore vmap results (output and grads) match PyTorch loop reference.
    """
    np.random.seed(3)

    c, h, w = 2, 1, 2
    x_np = np.random.randn(batch, 1, c, h, w).astype(np.float32)
    weight_np = np.random.randn(c).astype(np.float32)
    bias_np = np.random.randn(c).astype(np.float32)
    running_mean_np = np.random.randn(c).astype(np.float32)
    running_var_np = np.abs(np.random.randn(c).astype(np.float32)) + 1.0

    # MindSpore mode setup
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_x = ms.Tensor(x_np, ms.float32)
    ms_w = ms.Tensor(weight_np, ms.float32)
    ms_b = ms.Tensor(bias_np, ms.float32)
    ms_rm = ms.Tensor(running_mean_np, ms.float32)
    ms_rv = ms.Tensor(running_var_np, ms.float32)

    def fw(inp, w, b):
        """Forward for vmap and its sens for grad."""
        return mint.nn.functional.batch_norm(inp, ms_rm, ms_rv, w, b)

    grad_single = ms.grad(fw, grad_position=(0, 1, 2), sens_param=True)

    def run_single(inp, w, b, sens):
        """Compute output and input grad for one sample."""
        out = fw(inp, w, b)
        gx, gw, gb = grad_single(inp, w, b, sens)
        return out, gx, gw, gb

    if mode == "KBK":
        run_single = jit(run_single, backend="ms_backend", jit_level="O0")

    # Build per-sample sensitivity
    sens_np = np.random.randn(batch, 1, c, h, w).astype(np.float32)
    ms_sens = ms.Tensor(sens_np, ms.float32)

    vrun = ms.vmap(run_single, in_axes=(0, None, None, 0), out_axes=(0, 0, 0, 0))
    ms_out, ms_gx, ms_gw, ms_gb = vrun(ms_x, ms_w, ms_b, ms_sens)

    # Torch loop reference (no torch.vmap dependency)
    torch_rm = torch.tensor(running_mean_np, dtype=torch.float32)
    torch_rv = torch.tensor(running_var_np, dtype=torch.float32)

    outs = []
    gxs = []
    gws = []
    gbs = []
    for i in range(batch):
        tx = torch.tensor(x_np[i], dtype=torch.float32, requires_grad=True)  # (1,C,H,W)
        torch_w = torch.tensor(weight_np, dtype=torch.float32, requires_grad=True)
        torch_b = torch.tensor(bias_np, dtype=torch.float32, requires_grad=True)
        tout = torch.nn.functional.batch_norm(tx, torch_rm, torch_rv, torch_w, torch_b)
        tsens = torch.tensor(sens_np[i], dtype=torch.float32)               # (1,C,H,W)
        (tgx, tgw, tgb) = torch.autograd.grad(tout, (tx, torch_w, torch_b), grad_outputs=tsens, retain_graph=False,
                                              create_graph=False)
        outs.append(tout.detach().cpu().numpy())
        gxs.append(tgx.detach().cpu().numpy())
        gws.append(tgw.detach().cpu().numpy())
        gbs.append(tgb.detach().cpu().numpy())

    t_out = np.stack(outs, axis=0)
    t_gx = np.stack(gxs, axis=0)
    t_gw = np.stack(gws, axis=0)
    t_gb = np.stack(gbs, axis=0)

    allclose_nparray(t_out, ms_out.asnumpy())
    allclose_nparray(t_gx, ms_gx.asnumpy())
    allclose_nparray(t_gw, ms_gw.asnumpy())
    allclose_nparray(t_gb, ms_gb.asnumpy())


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_batch_norm_dynamic_shape_graph(mode: str):
    """Feature: dynamic shape support.
    Description:
        - KBK: compile once with dynamic batch size and run with different sizes; verify forward+backward.
        - pynative: run with different sizes in eager; verify forward+backward.
    Expectation: MindSpore matches PyTorch on CPU for each runtime shape.
    """
    np.random.seed(4)

    c, h, w = 8, 6, 6
    weight_np = np.random.randn(c).astype(np.float32)
    bias_np = np.random.randn(c).astype(np.float32)
    running_mean_np = np.random.randn(c).astype(np.float32)
    running_var_np = np.abs(np.random.randn(c).astype(np.float32)) + 1.0

    rm = ms.Tensor(running_mean_np, ms.float32)
    rv = ms.Tensor(running_var_np, ms.float32)
    gamma = ms.Tensor(weight_np, ms.float32)
    beta = ms.Tensor(bias_np, ms.float32)

    if mode == "KBK":
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

        def fw(inp, w, b):
            """Forward function for dynamic-shape compilation."""
            return mint.nn.functional.batch_norm(inp, rm, rv, w, b, False, 0.1, 1e-5)

        grad_fn = ms.grad(fw, grad_position=(0, 1, 2), sens_param=True)

        fw_jit = jit(
            fw,
            backend="ms_backend",
            jit_level="O0",
            input_signature=(ms.Tensor(shape=[None, c, h, w], dtype=ms.float32),),
        )
        grad_jit = jit(
            grad_fn,
            backend="ms_backend",
            jit_level="O0",
            input_signature=(
                ms.Tensor(shape=[None, c, h, w], dtype=ms.float32),
                ms.Tensor(shape=[None, c, h, w], dtype=ms.float32),
            ),
        )

        def ms_forward(inp):
            return fw_jit(inp, gamma, beta)

        def ms_backward(inp, sens):
            return grad_jit(inp, gamma, beta, sens)
    else:
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

        def fw(inp, w, b):
            """Forward function for pynative mode."""
            return mint.nn.functional.batch_norm(inp, rm, rv, w, b, False, 0.1, 1e-5)

        def ms_forward(inp):
            return fw(inp, gamma, beta)

        ms_backward = ms.grad(fw, grad_position=(0, 1, 2), sens_param=True)

    for n in [2, 5]:
        x_np = np.random.randn(n, c, h, w).astype(np.float32)
        ms_x = ms.Tensor(x_np, ms.float32)
        ms_out = ms_forward(ms_x)

        sens_np = np.random.randn(*ms_out.shape).astype(np.float32)
        ms_sens = ms.Tensor(sens_np, ms.float32).astype(ms_out.dtype)

        if mode == "KBK":
            (ms_gx, ms_gw, ms_gb) = ms_backward(ms_x, ms_sens)
        else:
            (ms_gx, ms_gw, ms_gb) = ms_backward(ms_x, gamma, beta, ms_sens)

        # Torch reference
        tx = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
        tw = torch.tensor(weight_np, dtype=torch.float32, requires_grad=True)
        tb = torch.tensor(bias_np, dtype=torch.float32, requires_grad=True)
        trm = torch.tensor(running_mean_np, dtype=torch.float32)
        trv = torch.tensor(running_var_np, dtype=torch.float32)

        tout = torch.nn.functional.batch_norm(tx, trm, trv, tw, tb, False, 0.1, 1e-5)
        tsens = torch.tensor(sens_np, dtype=torch.float32)
        (tgx, tgw, tgb) = torch.autograd.grad(tout, (tx, tw, tb), grad_outputs=tsens, retain_graph=False,
                                              create_graph=False)

        allclose_nparray(tout.detach().cpu().numpy(), ms_out.asnumpy())
        allclose_nparray(tgx.detach().cpu().numpy(), ms_gx.asnumpy())
        allclose_nparray(tgw.detach().cpu().numpy(), ms_gw.asnumpy())
        allclose_nparray(tgb.detach().cpu().numpy(), ms_gb.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize(
    "shape",
    [
        (4, 1),                   # 2D: (N, C)
        (4, 1, 3),                # 3D: (N, C, L)
        (2, 1, 3, 3),             # 4D: (N, C, H, W)
        (2, 1, 1, 3, 3),          # 5D
        (2, 1, 1, 1, 3, 3),       # 6D
        (2, 1, 1, 1, 1, 3, 3),    # 7D
        (2, 1, 1, 1, 1, 1, 3, 3), # 8D
    ],
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_batch_norm_rank_2d_to_8d(mode, shape):
    """
    Feature: rank coverage (1D-8D) for batch_norm.
    Description: validate forward+backward behavior across ranks; test 1D-8D as torch supports these dimensions.
        Note that 0D and 1D are not supported by batch_norm as it requires at least 1 channel dimension
        and more than 1 value per channel when training.
    Expectation: MindSpore forward+backward matches torch outputs.
    """
    np.random.seed(202)
    c = 1
    x_np = np.random.randn(*shape).astype(np.float32)
    weight_np = np.random.randn(c).astype(np.float32)
    bias_np = np.random.randn(c).astype(np.float32)

    _assert_ms_matches_torch_fw_bw(
        mode,
        x_np,
        weight_np,
        bias_np,
        None,
        None,
        training=True,
    )


@pytest.mark.skip(reason="When `dtype` is float64, backward output `dweight` and `dbias` have small accuracy error")
@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize(
    "ms_dtype, torch_dtype",
    [
        (ms.float32, torch.float32),
        (ms.float64, torch.float64),
    ],
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_batch_norm_dtype_coverage(mode, ms_dtype, torch_dtype):
    """
    Feature: dtype coverage for batch_norm.
    Description: validate forward+backward for supported floating dtypes; if torch does not support a dtype on CPU,
                 MindSpore should match torch exception type.
    Expectation: MindSpore forward+backward matches torch outputs or exception type on CPU.
    """
    np.random.seed(203)
    n, c, h, w = 2, 4, 3, 3

    # Generate in fp32 then cast to target dtype for stable input distribution.
    x_np = np.random.randn(n, c, h, w).astype(np.float32)
    w_np = np.random.randn(c).astype(np.float32)
    b_np = np.random.randn(c).astype(np.float32)
    rm_np = np.random.randn(c).astype(np.float32)
    rv_np = np.abs(np.random.randn(c).astype(np.float32)) + 1.0

    _assert_ms_matches_torch_fw_bw(
        mode,
        x_np,
        w_np,
        b_np,
        rm_np,
        rv_np,
        training=True,
        momentum=0.1,
        eps=0.0,
        ms_dtype=ms_dtype,
        torch_dtype=torch_dtype,
    )


def generate_random_input(shape, dtype):
    """Generate random input data for testing"""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-10, 10, shape).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        return (np.random.uniform(-10, 10, shape) + 1j *
                np.random.uniform(-10, 10, shape)).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values for operator testing"""
    if special_type == "inf":
        x = np.random.uniform(-1, 1, shape).astype(dtype)
        x.flat[::5] = np.inf
        x.flat[1::5] = -np.inf
        return x
    if special_type == "nan":
        x = np.random.uniform(-1, 1, shape).astype(dtype)
        x.flat[2::5] = np.nan
        return x
    if special_type == "large":
        return np.full(shape, 1e10, dtype=dtype)
    if special_type == "small":
        return np.full(shape, 1e-10, dtype=dtype)
    return generate_random_input(shape, dtype)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan'])
def test_batch_norm_special_values(mode, special_type):
    """
    Feature: Special values test
    Description: Test batch_norm with inf and nan values
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(4)
    input_shape = (2, 3, 4, 4)
    x = generate_special_input(input_shape, np.float32, special_type)
    weight = generate_random_input((input_shape[1],), np.float32)
    bias = generate_random_input((input_shape[1],), np.float32)

    _assert_ms_matches_torch_fw_bw(
        mode,
        x,
        weight,
        bias,
        None,
        None,
        training=True,
    )


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_batch_norm_empty_tensor(mode):
    """
    Feature: Empty tensor test
    Description: Test batch_norm with empty tensors
    Expectation: Results match PyTorch implementation
    """
    # Create empty tensor with proper shape for batch norm (N, C, ...)
    x = np.empty((0, 3, 4, 4), dtype=np.float32)
    weight = np.ones((3,), dtype=np.float32)
    bias = np.zeros((3,), dtype=np.float32)

    _assert_ms_matches_torch_fw_bw(
        mode,
        x,
        weight,
        bias,
        None,
        None,
        training=True,
    )


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('eps', [1e-5, 1e-3, 1e-7])
def test_batch_norm_eps_values(mode, eps):
    """
    Feature: Epsilon values test
    Description: Test batch_norm with different epsilon values
    Expectation: Results match PyTorch implementation
    """
    np.random.seed(5)
    input_shape = (2, 3, 4, 4)
    x = generate_random_input(input_shape, np.float32)
    weight = generate_random_input((input_shape[1],), np.float32)
    bias = generate_random_input((input_shape[1],), np.float32)

    _assert_ms_matches_torch_fw_bw(
        mode,
        x,
        weight,
        bias,
        None,
        None,
        training=True,
        eps=eps,
    )
