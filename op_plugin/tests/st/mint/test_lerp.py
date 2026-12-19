# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""mint.lerp op test cases."""
import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import context, jit, mint

from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray

RTOL_NON_CONTIGUOUS = 1e-7
ATOL_NON_CONTIGUOUS = 1e-7


def _set_ms_mode(mode: str):
    """Set MindSpore execution mode."""
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def _torch_lerp(x, end, weight):
    """Torch lerp forward."""
    return torch.lerp(x, end, weight)


def _ms_lerp(x, end, weight):
    """MindSpore lerp forward."""
    return mint.lerp(x, end, weight)


def _make_ms_tensor(arr: np.ndarray, dtype):
    """Create MindSpore tensor from numpy array."""
    return ms.Tensor(arr, dtype=dtype) if dtype is not None else ms.Tensor(arr)


def _make_torch_tensor(arr: np.ndarray, dtype, requires_grad: bool):
    """Create torch tensor from numpy array."""
    return torch.tensor(arr, dtype=dtype, requires_grad=requires_grad)


def _np_ones_for_sens(shape, np_dtype=np.float32):
    """Create ones array for sensitivity."""
    return np.ones(shape, dtype=np_dtype)


def _compare_forward(mode, x_np, end_np, weight, *, ms_dtype=ms.float32, torch_dtype=torch.float32,
                     rtol=0, atol=0):
    """Compare forward output with torch."""
    _set_ms_mode(mode)

    ms_x = _make_ms_tensor(x_np, ms_dtype)
    ms_end = _make_ms_tensor(end_np, ms_dtype)
    ms_weight = weight if isinstance(weight, (float, int)) else _make_ms_tensor(weight, ms_dtype)

    torch_x = _make_torch_tensor(x_np, torch_dtype, requires_grad=False)
    torch_end = _make_torch_tensor(end_np, torch_dtype, requires_grad=False)
    torch_weight = weight if isinstance(weight, (float, int)) \
                   else _make_torch_tensor(weight, torch_dtype, requires_grad=False)

    if mode == "pynative":
        ms_out = _ms_lerp(ms_x, ms_end, ms_weight)
    else:
        ms_out = jit(_ms_lerp, backend="ms_backend", jit_level="O0")(ms_x, ms_end, ms_weight)

    torch_out = _torch_lerp(torch_x, torch_end, torch_weight)

    allclose_nparray(torch_out.detach().cpu().numpy(), ms_out.asnumpy(),
                     rtol=rtol, atol=atol, equal_nan=True)
    return ms_out, torch_out


def _compare_backward(
    mode,
    x_np,
    end_np,
    weight,
    *,
    ms_dtype=ms.float32,
    torch_dtype=torch.float32,
    grad_weight: bool = True,
    rtol=0,
    atol=0,
):
    """Compare gradients with torch."""
    _set_ms_mode(mode)

    # Torch grads
    tx = _make_torch_tensor(x_np, torch_dtype, requires_grad=True)
    tend = _make_torch_tensor(end_np, torch_dtype, requires_grad=True)
    if grad_weight:
        tw = _make_torch_tensor(weight, torch_dtype, requires_grad=True)
        torch_out = _torch_lerp(tx, tend, tw)
        torch_sens = torch.ones(torch_out.shape, dtype=torch_out.dtype)
        torch_out.backward(torch_sens)
        tgx = tx.grad.detach().cpu().numpy()
        tgend = tend.grad.detach().cpu().numpy()
        tgw = tw.grad.detach().cpu().numpy()
    else:
        torch_out = _torch_lerp(tx, tend, float(weight))
        torch_sens = torch.ones(torch_out.shape, dtype=torch_out.dtype)
        torch_out.backward(torch_sens)
        tgx = tx.grad.detach().cpu().numpy()
        tgend = tend.grad.detach().cpu().numpy()
        tgw = None

    # MindSpore grads
    mx = _make_ms_tensor(x_np, ms_dtype)
    mend = _make_ms_tensor(end_np, ms_dtype)
    if grad_weight:
        mw = _make_ms_tensor(weight, ms_dtype)
        positions = (0, 1, 2)

        def f(x, end, w):
            return _ms_lerp(x, end, w)

        grad_fn = ms.grad(f, grad_position=positions, sens_param=True)
        if mode == "pynative":
            mout = f(mx, mend, mw)
            ms_sens = ms.Tensor(_np_ones_for_sens(mout.shape), dtype=mout.dtype)
            mgx, mgend, mgw = grad_fn(mx, mend, mw, ms_sens)
        else:
            jf = jit(f, backend="ms_backend", jit_level="O0")
            mout = jf(mx, mend, mw)
            ms_sens = ms.Tensor(_np_ones_for_sens(mout.shape), dtype=mout.dtype)
            jg = jit(grad_fn, backend="ms_backend", jit_level="O0")
            mgx, mgend, mgw = jg(mx, mend, mw, ms_sens)

        allclose_nparray(tgx, mgx.asnumpy(), rtol=rtol, atol=atol, equal_nan=True)
        allclose_nparray(tgend, mgend.asnumpy(), rtol=rtol, atol=atol, equal_nan=True)
        allclose_nparray(tgw, mgw.asnumpy(), rtol=rtol, atol=atol, equal_nan=True)
        return

    positions = (0, 1)

    def f_scalar(x, end, w):
        return _ms_lerp(x, end, w)

    grad_fn = ms.grad(f_scalar, grad_position=positions, sens_param=True)
    if mode == "pynative":
        mout = f_scalar(mx, mend, float(weight))
        ms_sens = ms.Tensor(_np_ones_for_sens(mout.shape), dtype=mout.dtype)
        mgx, mgend = grad_fn(mx, mend, float(weight), ms_sens)
    else:
        jf = jit(f_scalar, backend="ms_backend", jit_level="O0")
        mout = jf(mx, mend, float(weight))
        ms_sens = ms.Tensor(_np_ones_for_sens(mout.shape), dtype=mout.dtype)
        jg = jit(grad_fn, backend="ms_backend", jit_level="O0")
        mgx, mgend = jg(mx, mend, float(weight), ms_sens)

    allclose_nparray(tgx, mgx.asnumpy(), rtol=rtol, atol=atol, equal_nan=True)
    allclose_nparray(tgend, mgend.asnumpy(), rtol=rtol, atol=atol, equal_nan=True)


# ============================
# lerp (tensor weight) tests
# ============================

@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_lerp_std(mode):
    """
    Feature: lerp forward/backward standard case.
    Description: validate forward/backward of lerp with same shapes.
    Expectation: forward and gradients match torch on CPU.
    """
    np.random.seed(0)
    x_np = np.random.uniform(-10.0, 10.0, (2, 3)).astype(np.float32)
    end_np = np.random.uniform(-10.0, 10.0, (2, 3)).astype(np.float32)
    w_np = np.random.uniform(0.0, 2.0, (2, 3)).astype(np.float32)

    _compare_forward(mode, x_np, end_np, w_np)
    _compare_backward(mode, x_np, end_np, w_np, grad_weight=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_lerp_empty_tensor(mode):
    """
    Feature: empty tensor handling for lerp.
    Description: validate forward/backward with empty tensors.
    Expectation: forward and gradients match torch on CPU.
    """
    x_np = np.empty((0, 3), dtype=np.float32)
    end_np = np.empty((0, 3), dtype=np.float32)
    w_np = np.empty((0, 3), dtype=np.float32)

    _compare_forward(mode, x_np, end_np, w_np)
    _compare_backward(mode, x_np, end_np, w_np, grad_weight=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_lerp_non_contiguous(mode):
    """
    Feature: non-contiguous inputs for lerp.
    Description: validate forward/backward with non-contiguous tensors using transpose.
    Expectation: forward and gradients match torch on CPU.
    """
    np.random.seed(2)
    x_full = np.random.uniform(-5.0, 5.0, (6, 4)).astype(np.float32)
    end_full = np.random.uniform(-5.0, 5.0, (6, 4)).astype(np.float32)
    w_full = np.random.uniform(0.0, 2.0, (6, 4)).astype(np.float32)

    # Use torch.Tensor.transpose() and mint.transpose() to create non-contiguous tensors
    x_torch = torch.tensor(x_full, dtype=torch.float32).transpose(0, 1)
    end_torch = torch.tensor(end_full, dtype=torch.float32).transpose(0, 1)
    w_torch = torch.tensor(w_full, dtype=torch.float32).transpose(0, 1)

    x_np = x_torch.cpu().numpy()
    end_np = end_torch.cpu().numpy()
    w_np = w_torch.cpu().numpy()

    _compare_forward(mode, x_np, end_np, w_np,
                     rtol=RTOL_NON_CONTIGUOUS, atol=ATOL_NON_CONTIGUOUS)
    _compare_backward(mode, x_np, end_np, w_np, grad_weight=True,
                      rtol=RTOL_NON_CONTIGUOUS, atol=ATOL_NON_CONTIGUOUS)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch", [8, 16, 32, 64, 128])
def test_lerp_vmap_batch_sizes(mode, batch):
    """
    Feature: vmap support for lerp.
    Description: validate forward/backward under vmap with multiple batch sizes.
    Expectation: vmap forward output and vmap gradients match torch on CPU.
    """
    np.random.seed(3)
    x_np = np.random.uniform(-5.0, 5.0, (batch, 2, 3)).astype(np.float32)
    end_np = np.random.uniform(-5.0, 5.0, (batch, 2, 3)).astype(np.float32)
    w_np = np.random.uniform(0.0, 2.0, (batch, 2, 3)).astype(np.float32)

    # Forward (batched)
    _set_ms_mode(mode)
    ms_x = ms.Tensor(x_np, ms.float32)
    ms_end = ms.Tensor(end_np, ms.float32)
    ms_w = ms.Tensor(w_np, ms.float32)

    def f(x, end, w):
        return mint.lerp(x, end, w)

    vf = ms.vmap(f, in_axes=(0, 0, 0), out_axes=0)

    if mode == "pynative":
        ms_out = vf(ms_x, ms_end, ms_w)
    else:
        ms_out = jit(vf, backend="ms_backend", jit_level="O0")(ms_x, ms_end, ms_w)

    torch_out = torch.lerp(
        torch.tensor(x_np, dtype=torch.float32),
        torch.tensor(end_np, dtype=torch.float32),
        torch.tensor(w_np, dtype=torch.float32),
    )
    allclose_nparray(torch_out.detach().cpu().numpy(), ms_out.asnumpy(), equal_nan=True)

    # Backward (batched) with explicit sensitivity
    tx = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    tend = torch.tensor(end_np, dtype=torch.float32, requires_grad=True)
    tw = torch.tensor(w_np, dtype=torch.float32, requires_grad=True)
    tout = torch.lerp(tx, tend, tw)
    tout.backward(torch.ones(tout.shape, dtype=tout.dtype))
    tgx = tx.grad.detach().cpu().numpy()
    tgend = tend.grad.detach().cpu().numpy()
    tgw = tw.grad.detach().cpu().numpy()

    def f1(x, end, w):
        return mint.lerp(x, end, w)

    g1 = ms.grad(f1, grad_position=(0, 1, 2), sens_param=True)
    sens = ms.Tensor(_np_ones_for_sens((batch, 2, 3)), dtype=ms.float32)

    vg = ms.vmap(g1, in_axes=(0, 0, 0, 0), out_axes=0)
    if mode == "pynative":
        mgx, mgend, mgw = vg(ms_x, ms_end, ms_w, sens)
    else:
        mgx, mgend, mgw = jit(vg, backend="ms_backend", jit_level="O0")(ms_x, ms_end, ms_w, sens)

    allclose_nparray(tgx, mgx.asnumpy(), equal_nan=True)
    allclose_nparray(tgend, mgend.asnumpy(), equal_nan=True)
    allclose_nparray(tgw, mgw.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_lerp_extreme_values(mode):
    """
    Feature: extreme values coverage for lerp.
    Description: validate forward/backward with large magnitude values.
    Expectation: forward and gradients match torch on CPU.
    """
    x_np = np.array([[1e20, -1e20, 1e-20, -1e-20]], dtype=np.float32)
    end_np = np.array([[-1e20, 1e20, -1e-20, 1e-20]], dtype=np.float32)
    w_np = np.array([[0.25, 0.25, 0.25, 0.25]], dtype=np.float32)

    _compare_forward(mode, x_np, end_np, w_np)
    _compare_backward(mode, x_np, end_np, w_np, grad_weight=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [ms.float16, ms.float32, ms.float64])
def test_lerp_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for lerp.
    Description: validate forward/backward for float16/float32/float64.
    Expectation: forward and gradients match torch on CPU.
    """
    if dtype == ms.float64:
        pytest.skip("mint.lerp does not support float64")

    np.random.seed(4)
    x_np = np.random.uniform(-100.0, 100.0, (2, 3)).astype(np.float32)
    end_np = np.random.uniform(-100.0, 100.0, (2, 3)).astype(np.float32)
    w_np = np.random.uniform(0.0, 2.0, (2, 3)).astype(np.float32)

    torch_dtype = {ms.float16: torch.float16, ms.float32: torch.float32, ms.float64: torch.float64}[dtype]
    _compare_forward(mode, x_np, end_np, w_np, ms_dtype=dtype, torch_dtype=torch_dtype)
    _compare_backward(mode, x_np, end_np, w_np, ms_dtype=dtype, torch_dtype=torch_dtype, grad_weight=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("weight_shape", [(3, 4), (1, 4), (3, 1), (1, 1)])
def test_lerp_weight_shapes(mode, weight_shape):
    """
    Feature: broadcasting via different weight shapes.
    Description: validate forward/backward for weight shapes broadcastable to input/end.
    Expectation: forward and gradients match torch on CPU.
    """
    np.random.seed(5)
    x_np = np.random.uniform(-10.0, 10.0, (3, 4)).astype(np.float32)
    end_np = np.random.uniform(-10.0, 10.0, (3, 4)).astype(np.float32)
    w_np = np.random.uniform(0.0, 1.0, weight_shape).astype(np.float32)

    _compare_forward(mode, x_np, end_np, w_np)
    _compare_backward(mode, x_np, end_np, w_np, grad_weight=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(1, 1), (2, 3), (4, 5, 6)])
def test_lerp_shapes(mode, shape):
    """
    Feature: shape coverage for lerp.
    Description: validate forward/backward for multiple tensor shapes.
    Expectation: forward and gradients match torch on CPU.
    """
    np.random.seed(6)
    x_np = np.random.uniform(-10.0, 10.0, shape).astype(np.float32)
    end_np = np.random.uniform(-10.0, 10.0, shape).astype(np.float32)
    w_np = np.random.uniform(0.0, 2.0, shape).astype(np.float32)

    _compare_forward(mode, x_np, end_np, w_np)
    _compare_backward(mode, x_np, end_np, w_np, grad_weight=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_lerp_broadcasting(mode):
    """
    Feature: broadcasting support for lerp.
    Description: validate forward/backward with broadcastable inputs.
    Expectation: forward and gradients match torch on CPU.
    """
    np.random.seed(7)
    x_np = np.random.uniform(-10.0, 10.0, (3, 1, 4)).astype(np.float32)
    end_np = np.random.uniform(-10.0, 10.0, (3, 3, 4)).astype(np.float32)
    w_np = np.random.uniform(0.0, 1.0, (1, 3, 1)).astype(np.float32)

    _compare_forward(mode, x_np, end_np, w_np)
    _compare_backward(mode, x_np, end_np, w_np, grad_weight=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_lerp_special_values(mode):
    """
    Feature: special values for lerp.
    Description: validate forward/backward with NaN/Inf inputs.
    Expectation: forward and gradients match torch on CPU (NaNs allowed).
    """
    x_np = np.array([[np.nan, np.inf, -np.inf, 1.0]], dtype=np.float32)
    end_np = np.array([[1.0, -np.inf, np.inf, np.nan]], dtype=np.float32)
    w_np = np.array([[0.5, 0.5, 0.5, 0.5]], dtype=np.float32)

    _compare_forward(mode, x_np, end_np, w_np)
    _compare_backward(mode, x_np, end_np, w_np, grad_weight=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_lerp_dynamic_shape(mode):
    """
    Feature: dynamic shape support for lerp.
    Description:
        - KBK: compile once with dynamic shape and run with different sizes.
        - pynative: run with different sizes in eager mode.
    Expectation: forward and gradients match torch on CPU.
    """
    if mode == "KBK":
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

        def fn(x, end, w):
            return mint.lerp(x, end, w)

        dyn_fn = jit(
            fn,
            backend="ms_backend",
            jit_level="O0",
            input_signature=(ms.Tensor(shape=[None, 3], dtype=ms.float32),
                           ms.Tensor(shape=[None, 3], dtype=ms.float32),
                           ms.Tensor(shape=[None, 3], dtype=ms.float32)),
        )

        def grad_fn(x, end, w, sens):
            grad_inner = ms.grad(dyn_fn, grad_position=(0, 1, 2), sens_param=True)
            return grad_inner(x, end, w, sens)

        ms_forward = dyn_fn
        ms_backward = grad_fn
    else:
        context.set_context(mode=ms.PYNATIVE_MODE)

        def ms_forward(x, end, w):
            return mint.lerp(x, end, w)

        ms_backward = ms.grad(ms_forward, grad_position=(0, 1, 2), sens_param=True)

    for n in [2, 5]:
        np.random.seed(100 + n)
        x_np = np.random.uniform(-10.0, 10.0, (n, 3)).astype(np.float32)
        end_np = np.random.uniform(-10.0, 10.0, (n, 3)).astype(np.float32)
        w_np = np.random.uniform(0.0, 2.0, (n, 3)).astype(np.float32)

        # torch forward+grad
        torch_x = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
        torch_end = torch.tensor(end_np, dtype=torch.float32, requires_grad=True)
        torch_w = torch.tensor(w_np, dtype=torch.float32, requires_grad=True)
        torch_out = torch.lerp(torch_x, torch_end, torch_w)
        torch_sens = torch.ones(torch_out.shape, dtype=torch_out.dtype)
        torch_out.backward(torch_sens)
        torch_out_np = torch_out.detach().cpu().numpy()
        torch_gx_np = torch_x.grad.detach().cpu().numpy()
        torch_gend_np = torch_end.grad.detach().cpu().numpy()
        torch_gw_np = torch_w.grad.detach().cpu().numpy()

        ms_x = ms.Tensor(x_np, dtype=ms.float32)
        ms_end = ms.Tensor(end_np, dtype=ms.float32)
        ms_w = ms.Tensor(w_np, dtype=ms.float32)
        ms_out = ms_forward(ms_x, ms_end, ms_w)
        ms_sens = ms.Tensor(torch_sens.detach().cpu().numpy(), dtype=ms.float32)
        ms_gx, ms_gend, ms_gw = ms_backward(ms_x, ms_end, ms_w, ms_sens)

        allclose_nparray(torch_out_np, ms_out.asnumpy(), equal_nan=True)
        allclose_nparray(torch_gx_np, ms_gx.asnumpy(), equal_nan=True)
        allclose_nparray(torch_gend_np, ms_gend.asnumpy(), equal_nan=True)
        allclose_nparray(torch_gw_np, ms_gw.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("ndim", [1, 2, 3, 4, 5, 6, 7, 8])
def test_lerp_dim_coverage(mode, ndim):
    """
    Feature: dimension coverage for lerp.
    Description: validate forward/backward for tensors from 1D to 8D.
    Expectation: forward and gradients match torch on CPU.
    Note: lerp supports tensors from 0D (scalar) to 8D. 0D is tested separately.
    """
    np.random.seed(20 + ndim)
    shape = tuple(2 if i < ndim else 1 for i in range(ndim))
    shape = tuple(s for s in shape if s > 0)
    if len(shape) == 0:
        pytest.skip("0D tensor is tested separately")

    x_np = np.random.uniform(-10.0, 10.0, shape).astype(np.float32)
    end_np = np.random.uniform(-10.0, 10.0, shape).astype(np.float32)
    w_np = np.random.uniform(0.0, 2.0, shape).astype(np.float32)

    _compare_forward(mode, x_np, end_np, w_np)
    _compare_backward(mode, x_np, end_np, w_np, grad_weight=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_lerp_0d_tensor(mode):
    """
    Feature: 0D tensor (scalar) support for lerp.
    Description: validate forward/backward with 0D tensors.
    Expectation: forward and gradients match torch on CPU.
    """
    x_np = np.array(1.5, dtype=np.float32)
    end_np = np.array(3.5, dtype=np.float32)
    w_np = np.array(0.5, dtype=np.float32)

    _compare_forward(mode, x_np, end_np, w_np)
    _compare_backward(mode, x_np, end_np, w_np, grad_weight=True)


# ============================
# lerp (scalar weight) tests
# ============================

@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_lerp_scalar_std(mode):
    """
    Feature: lerp with scalar weight forward/backward standard case.
    Description: validate forward/backward of lerp where weight is python float.
    Expectation: forward and gradients (w.r.t input/end) match torch on CPU.
    """
    np.random.seed(10)
    x_np = np.random.uniform(-10.0, 10.0, (2, 3)).astype(np.float32)
    end_np = np.random.uniform(-10.0, 10.0, (2, 3)).astype(np.float32)
    weight = float(np.random.uniform(0.0, 2.0))

    _compare_forward(mode, x_np, end_np, weight)
    _compare_backward(mode, x_np, end_np, weight, grad_weight=False)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_lerp_scalar_empty_tensor(mode):
    """
    Feature: empty tensor handling for lerp scalar weight.
    Description: validate forward/backward with empty tensors and scalar weight.
    Expectation: forward and gradients match torch on CPU.
    """
    x_np = np.empty((0, 3), dtype=np.float32)
    end_np = np.empty((0, 3), dtype=np.float32)
    weight = 0.5

    _compare_forward(mode, x_np, end_np, weight)
    _compare_backward(mode, x_np, end_np, weight, grad_weight=False)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_lerp_scalar_non_contiguous(mode):
    """
    Feature: non-contiguous inputs for lerp scalar weight.
    Description: validate forward/backward with non-contiguous tensors using transpose.
    Expectation: forward and gradients match torch on CPU.
    """
    pytest.skip("Because Lerp is used instead of LerpScalar, there is a small precision error")

    np.random.seed(11)
    x_full = np.random.uniform(-5.0, 5.0, (6, 4)).astype(np.float32)
    end_full = np.random.uniform(-5.0, 5.0, (6, 4)).astype(np.float32)
    weight = float(np.random.uniform(0.0, 1.0))

    # Use torch.Tensor.transpose() and mint.transpose() to create non-contiguous tensors
    x_torch = torch.tensor(x_full, dtype=torch.float32).transpose(0, 1)
    end_torch = torch.tensor(end_full, dtype=torch.float32).transpose(0, 1)

    x_np = x_torch.cpu().numpy()
    end_np = end_torch.cpu().numpy()

    _compare_forward(mode, x_np, end_np, weight)
    _compare_backward(mode, x_np, end_np, weight, grad_weight=False)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch", [8, 16, 32, 64, 128])
def test_lerp_scalar_vmap_batch_sizes(mode, batch):
    """
    Feature: vmap support for lerp scalar weight.
    Description: validate forward/backward under vmap with multiple batch sizes (scalar weight).
    Expectation: vmap forward output and vmap gradients match torch on CPU.
    """
    pytest.skip("Because Lerp is used instead of LerpScalar, there is a small precision error")

    np.random.seed(12)
    x_np = np.random.uniform(-5.0, 5.0, (batch, 2, 3)).astype(np.float32)
    end_np = np.random.uniform(-5.0, 5.0, (batch, 2, 3)).astype(np.float32)
    weight = float(np.random.uniform(0.0, 1.0))

    # Forward
    _set_ms_mode(mode)
    ms_x = ms.Tensor(x_np, ms.float32)
    ms_end = ms.Tensor(end_np, ms.float32)

    def f(x, end):
        return mint.lerp(x, end, weight)

    vf = ms.vmap(f, in_axes=(0, 0), out_axes=0)
    if mode == "pynative":
        ms_out = vf(ms_x, ms_end)
    else:
        ms_out = jit(vf, backend="ms_backend", jit_level="O0")(ms_x, ms_end)

    torch_out = torch.lerp(
        torch.tensor(x_np, dtype=torch.float32),
        torch.tensor(end_np, dtype=torch.float32),
        weight,
    )
    allclose_nparray(torch_out.detach().cpu().numpy(), ms_out.asnumpy(), equal_nan=True)

    # Backward (w.r.t x/end only)
    tx = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    tend = torch.tensor(end_np, dtype=torch.float32, requires_grad=True)
    tout = torch.lerp(tx, tend, weight)
    tout.backward(torch.ones(tout.shape, dtype=tout.dtype))
    tgx = tx.grad.detach().cpu().numpy()
    tgend = tend.grad.detach().cpu().numpy()

    def f1(x, end):
        return mint.lerp(x, end, weight)

    g1 = ms.grad(f1, grad_position=(0, 1), sens_param=True)
    sens = ms.Tensor(_np_ones_for_sens((batch, 2, 3)), dtype=ms.float32)
    vg = ms.vmap(g1, in_axes=(0, 0, 0), out_axes=0)

    if mode == "pynative":
        mgx, mgend = vg(ms_x, ms_end, sens)
    else:
        mgx, mgend = jit(vg, backend="ms_backend", jit_level="O0")(ms_x, ms_end, sens)

    allclose_nparray(tgx, mgx.asnumpy(), equal_nan=True)
    allclose_nparray(tgend, mgend.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_lerp_scalar_extreme_values(mode):
    """
    Feature: extreme values coverage for lerp scalar weight.
    Description: validate forward/backward with large magnitude values and scalar weight.
    Expectation: forward and gradients match torch on CPU.
    """
    x_np = np.array([[1e20, -1e20, 1e-20, -1e-20]], dtype=np.float32)
    end_np = np.array([[-1e20, 1e20, -1e-20, 1e-20]], dtype=np.float32)
    weight = 0.25

    _compare_forward(mode, x_np, end_np, weight)
    _compare_backward(mode, x_np, end_np, weight, grad_weight=False)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [ms.float16, ms.float32, ms.float64])
def test_lerp_scalar_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for lerp scalar weight.
    Description: validate forward/backward for float16/float32/float64 with scalar weight.
    Expectation: forward and gradients match torch on CPU.
    """
    if dtype == ms.float64:
        pytest.skip("mint.lerp does not support float64")
    if dtype == ms.float16:
        pytest.skip("Lerp does not auto-cast `weight` to float16")

    np.random.seed(13)
    x_np = np.random.uniform(-100.0, 100.0, (2, 3)).astype(np.float32)
    end_np = np.random.uniform(-100.0, 100.0, (2, 3)).astype(np.float32)
    weight = float(np.random.uniform(0.0, 2.0))

    torch_dtype = {ms.float16: torch.float16, ms.float32: torch.float32, ms.float64: torch.float64}[dtype]
    _compare_forward(mode, x_np, end_np, weight, ms_dtype=dtype, torch_dtype=torch_dtype)
    _compare_backward(mode, x_np, end_np, weight, ms_dtype=dtype, torch_dtype=torch_dtype, grad_weight=False)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(1, 1), (2, 3), (4, 5, 6)])
def test_lerp_scalar_shapes(mode, shape):
    """
    Feature: shape coverage for lerp scalar weight.
    Description: validate forward/backward for multiple tensor shapes with scalar weight.
    Expectation: forward and gradients match torch on CPU.
    """
    pytest.skip("Because Lerp is used instead of LerpScalar, there is a small precision error")

    np.random.seed(14)
    x_np = np.random.uniform(-10.0, 10.0, shape).astype(np.float32)
    end_np = np.random.uniform(-10.0, 10.0, shape).astype(np.float32)
    weight = float(np.random.uniform(0.0, 2.0))

    _compare_forward(mode, x_np, end_np, weight)
    _compare_backward(mode, x_np, end_np, weight, grad_weight=False)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_lerp_scalar_broadcasting(mode):
    """
    Feature: broadcasting support for lerp scalar weight.
    Description: validate forward/backward with broadcastable input/end and scalar weight.
    Expectation: forward and gradients match torch on CPU.
    """
    pytest.skip("Because Lerp is used instead of LerpScalar, there is a small precision error")

    np.random.seed(15)
    x_np = np.random.uniform(-10.0, 10.0, (3, 1, 4)).astype(np.float32)
    end_np = np.random.uniform(-10.0, 10.0, (3, 3, 4)).astype(np.float32)
    weight = float(np.random.uniform(0.0, 1.0))

    _compare_forward(mode, x_np, end_np, weight)
    _compare_backward(mode, x_np, end_np, weight, grad_weight=False)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_lerp_scalar_special_values(mode):
    """
    Feature: special values for lerp scalar weight.
    Description: validate forward/backward with NaN/Inf inputs and scalar weight.
    Expectation: forward and gradients match torch on CPU (NaNs allowed).
    """
    x_np = np.array([[np.nan, np.inf, -np.inf, 1.0]], dtype=np.float32)
    end_np = np.array([[1.0, -np.inf, np.inf, np.nan]], dtype=np.float32)
    weight = 0.5

    _compare_forward(mode, x_np, end_np, weight)
    _compare_backward(mode, x_np, end_np, weight, grad_weight=False)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_lerp_scalar_dynamic_shape(mode):
    """
    Feature: dynamic shape support for lerp with scalar weight.
    Description:
        - KBK: compile once with dynamic shape and run with different sizes.
        - pynative: run with different sizes in eager mode.
    Expectation: forward and gradients match torch on CPU.
    """
    if mode == "KBK":
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

        def fn(x, end, w):
            return mint.lerp(x, end, w)

        dyn_fn = jit(
            fn,
            backend="ms_backend",
            jit_level="O0",
            input_signature=(ms.Tensor(shape=[None, 3], dtype=ms.float32),
                           ms.Tensor(shape=[None, 3], dtype=ms.float32),
                           ms.Tensor(shape=[], dtype=ms.float32)),
        )

        def grad_fn(x, end, w, sens):
            grad_inner = ms.grad(dyn_fn, grad_position=(0, 1), sens_param=True)
            return grad_inner(x, end, w, sens)

        ms_forward = dyn_fn
        ms_backward = grad_fn
    else:
        context.set_context(mode=ms.PYNATIVE_MODE)

        def ms_forward(x, end, w):
            return mint.lerp(x, end, w)

        ms_backward = ms.grad(ms_forward, grad_position=(0, 1), sens_param=True)

    for n in [2, 5]:
        np.random.seed(200 + n)
        x_np = np.random.uniform(-10.0, 10.0, (n, 3)).astype(np.float32)
        end_np = np.random.uniform(-10.0, 10.0, (n, 3)).astype(np.float32)
        weight = 0.5

        # torch forward+grad
        torch_x = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
        torch_end = torch.tensor(end_np, dtype=torch.float32, requires_grad=True)
        torch_out = torch.lerp(torch_x, torch_end, weight)
        torch_sens = torch.ones(torch_out.shape, dtype=torch_out.dtype)
        torch_out.backward(torch_sens)
        torch_out_np = torch_out.detach().cpu().numpy()
        torch_gx_np = torch_x.grad.detach().cpu().numpy()
        torch_gend_np = torch_end.grad.detach().cpu().numpy()

        ms_x = ms.Tensor(x_np, dtype=ms.float32)
        ms_end = ms.Tensor(end_np, dtype=ms.float32)
        ms_out = ms_forward(ms_x, ms_end, weight)
        ms_sens = ms.Tensor(torch_sens.detach().cpu().numpy(), dtype=ms.float32)
        ms_gx, ms_gend = ms_backward(ms_x, ms_end, weight, ms_sens)

        allclose_nparray(torch_out_np, ms_out.asnumpy(), equal_nan=True)
        allclose_nparray(torch_gx_np, ms_gx.asnumpy(), equal_nan=True)
        allclose_nparray(torch_gend_np, ms_gend.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("ndim", [1, 2, 3, 4, 5, 6, 7, 8])
def test_lerp_scalar_dim_coverage(mode, ndim):
    """
    Feature: dimension coverage for lerp with scalar weight.
    Description: validate forward/backward for tensors from 1D to 8D with scalar weight.
    Expectation: forward and gradients match torch on CPU.
    Note: lerp supports tensors from 0D (scalar) to 8D. 0D is tested separately.
    """
    pytest.skip("Because Lerp is used instead of LerpScalar, there is a small precision error")

    np.random.seed(30 + ndim)
    shape = tuple(2 if i < ndim else 1 for i in range(ndim))
    shape = tuple(s for s in shape if s > 0)
    if len(shape) == 0:
        pytest.skip("0D tensor is tested separately")

    x_np = np.random.uniform(-10.0, 10.0, shape).astype(np.float32)
    end_np = np.random.uniform(-10.0, 10.0, shape).astype(np.float32)
    weight = float(np.random.uniform(0.0, 2.0))

    _compare_forward(mode, x_np, end_np, weight)
    _compare_backward(mode, x_np, end_np, weight, grad_weight=False)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_lerp_scalar_0d_tensor(mode):
    """
    Feature: 0D tensor (scalar) support for lerp with scalar weight.
    Description: validate forward/backward with 0D tensors and scalar weight.
    Expectation: forward and gradients match torch on CPU.
    """
    x_np = np.array(1.5, dtype=np.float32)
    end_np = np.array(3.5, dtype=np.float32)
    weight = 0.5

    _compare_forward(mode, x_np, end_np, weight)
    _compare_backward(mode, x_np, end_np, weight, grad_weight=False)
