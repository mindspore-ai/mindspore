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

"""mint.float_power op test case"""
# pylint: disable=unused-variable
import torch
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


def generate_random_positive(shape, dtype, low=0.5, high=2.0):
    """Random positive values for stable float_power (avoid invalid real powers)."""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(1, 5, size=shape).astype(dtype)
    return np.random.uniform(low, high, size=shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Ones gradient for backward tests."""
    return np.ones(shape, dtype=dtype)


def torch_float_power_forward(a, b):
    """PyTorch reference; supports tensor or scalar operands."""
    return torch.float_power(a, b)


def torch_grad_tensor_tensor(pt_a, pt_b, grad_out):
    """Gradients w.r.t. both tensor inputs."""
    pt_a = pt_a.clone().detach().requires_grad_(True)
    pt_b = pt_b.clone().detach().requires_grad_(True)
    out = torch_float_power_forward(pt_a, pt_b)
    out.backward(grad_out)
    return pt_a.grad, pt_b.grad


def torch_grad_tensor_scalar(pt_a, scalar_b, grad_out):
    """Gradient w.r.t. tensor when exponent is a Python scalar."""
    pt_a = pt_a.clone().detach().requires_grad_(True)
    out = torch_float_power_forward(pt_a, scalar_b)
    out.backward(grad_out)
    return pt_a.grad


def torch_grad_scalar_tensor(scalar_a, pt_b, grad_out):
    """Gradient w.r.t. exponent tensor when base is scalar."""
    pt_b = pt_b.clone().detach().requires_grad_(True)
    out = torch_float_power_forward(scalar_a, pt_b)
    out.backward(grad_out)
    return pt_b.grad


def allclose_fp64(ms_t, pt_t, **kwargs):
    """Compare MindSpore float64 output with torch.float_power (float64)."""
    e = pt_t.detach().numpy().astype(np.float64)
    a = ms_t.asnumpy().astype(np.float64)
    kw = {'rtol': 0, 'atol': 0, **kwargs}
    allclose_nparray(e, a, **kw)


def allclose_fp32(ms_t, pt_t, **kwargs):
    """Compare MindSpore output with torch.float_power in float32."""
    e = pt_t.detach().numpy().astype(np.float32)
    a = ms_t.asnumpy().astype(np.float32)
    kw = {'rtol': 0, 'atol': 0, **kwargs}
    allclose_nparray(e, a, **kw)


def allclose_grad(pt_g, ms_g, **kwargs):
    """Compare gradients; align dtypes to float64 for strict match."""
    e = pt_g.detach().numpy().astype(np.float64)
    a = ms_g.asnumpy().astype(np.float64)
    kw = {'rtol': 0, 'atol': 0, **kwargs}
    allclose_nparray(e, a, **kw)


def float_power_forward_tt(x, y):
    """mint.float_power(tensor, tensor)."""
    return mint.float_power(x, y)


def float_power_backward_tt(x, y):
    """Gradients w.r.t. both tensors."""

    def fn(x_, y_):
        return mint.float_power(x_, y_).sum()

    return ops.grad(fn, (0, 1))(x, y)


def float_power_forward_ts(x, scalar_exp):
    """mint.float_power(tensor, scalar)."""
    return mint.float_power(x, scalar_exp)


def float_power_backward_ts(x, scalar_exp):
    """Gradient w.r.t. tensor only."""

    def fn(x_):
        return mint.float_power(x_, scalar_exp).sum()

    return ops.grad(fn, (0,))(x)


def float_power_forward_st(base_scalar, y):
    """mint.float_power(scalar, tensor)."""
    return mint.float_power(base_scalar, y)


def float_power_backward_st(base_scalar, y):
    """Gradient w.r.t. exponent tensor."""

    def fn(y_):
        return mint.float_power(base_scalar, y_).sum()

    return ops.grad(fn, (0,))(y)


def _jit_fwd_tt():
    return jit(float_power_forward_tt, backend="ms_backend", jit_level="O0")


def _jit_bwd_tt():
    return jit(float_power_backward_tt, backend="ms_backend", jit_level="O0")


def _jit_fwd_ts(scalar_exp):
    def f(x_):
        return float_power_forward_ts(x_, scalar_exp)
    return jit(f, backend="ms_backend", jit_level="O0")


def _jit_bwd_ts(scalar_exp):
    def f(x_):
        return float_power_backward_ts(x_, scalar_exp)
    return jit(f, backend="ms_backend", jit_level="O0")


def _jit_fwd_st(scalar_base):
    def f(y_):
        return float_power_forward_st(scalar_base, y_)
    return jit(f, backend="ms_backend", jit_level="O0")


def _jit_bwd_st(scalar_base):
    def f(y_):
        return float_power_backward_st(scalar_base, y_)
    return jit(f, backend="ms_backend", jit_level="O0")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_float_power_tensor_tensor_std(mode):
    """
    Feature: mint.float_power with two tensors.
    Description: Same shape; forward float64; backward vs torch.
    Expectation: Zero diff vs torch_cpu.
    """
    np.random.seed(42)
    shape = (2, 3, 4)
    x_np = generate_random_positive(shape, np.float32)
    y_np = generate_random_positive(shape, np.float32)
    pt_x = torch.tensor(x_np, dtype=torch.float32)
    pt_y = torch.tensor(y_np, dtype=torch.float32)
    expect = torch_float_power_forward(pt_x, pt_y)

    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        out = float_power_forward_tt(ms_x, ms_y)
        gx, gy = float_power_backward_tt(ms_x, ms_y)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        out = _jit_fwd_tt()(ms_x, ms_y)
        gx, gy = _jit_bwd_tt()(ms_x, ms_y)

    allclose_fp64(out, expect, equal_nan=True)
    grad = torch.ones_like(expect, dtype=torch.float64)
    egx, egy = torch_grad_tensor_tensor(pt_x, pt_y, grad)
    allclose_grad(egx, gx, equal_nan=True)
    allclose_grad(egy, gy, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_float_power_broadcast(mode):
    """
    Feature: Broadcasting operands.
    Description: (2,1,4) with (1,3,4).
    Expectation: Match torch.float_power after broadcast.
    """
    np.random.seed(45)
    x_np = generate_random_positive((2, 1, 4), np.float32)
    y_np = generate_random_positive((1, 3, 4), np.float32)
    pt_x = torch.tensor(x_np, dtype=torch.float32)
    pt_y = torch.tensor(y_np, dtype=torch.float32)
    expect = torch_float_power_forward(pt_x, pt_y)
    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        out = float_power_forward_tt(ms_x, ms_y)
        gx, gy = float_power_backward_tt(ms_x, ms_y)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        out = _jit_fwd_tt()(ms_x, ms_y)
        gx, gy = _jit_bwd_tt()(ms_x, ms_y)
    allclose_fp64(out, expect, equal_nan=True)
    grad = torch.ones_like(expect, dtype=torch.float64)
    egx, egy = torch_grad_tensor_tensor(pt_x, pt_y, grad)
    allclose_grad(egx, gx, equal_nan=True)
    allclose_grad(egy, gy, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_float_power_dtypes(mode, dtype):
    """
    Feature: mint.float_power with multiple floating dtypes.
    Description: Output is float64; compare to torch.float_power.
    Expectation: Forward/backward for differentiable dtypes.
    """
    np.random.seed(46)
    shape = (2, 3)
    x_np = generate_random_positive(shape, dtype)
    y_np = generate_random_positive(shape, dtype)
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    td = torch_dtype_map[dtype]
    pt_x = torch.tensor(x_np, dtype=td)
    pt_y = torch.tensor(y_np, dtype=td)
    expect = torch_float_power_forward(pt_x, pt_y)
    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        out = float_power_forward_tt(ms_x, ms_y)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        out = _jit_fwd_tt()(ms_x, ms_y)
    allclose_fp64(out, expect, equal_nan=True)
    if needs_backward(dtype):
        if mode == 'pynative':
            gx, gy = float_power_backward_tt(ms_x, ms_y)
        else:
            gx, gy = _jit_bwd_tt()(ms_x, ms_y)
        grad = torch.ones_like(expect, dtype=torch.float64)
        egx, egy = torch_grad_tensor_tensor(pt_x, pt_y, grad)
        allclose_grad(egx, gx, equal_nan=True)
        allclose_grad(egy, gy, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_float_power_rank0(mode):
    """
    Feature: 0-dimensional tensor operands (SKILL 0D-8D coverage).
    Description: Scalar tensors; forward float64; backward vs torch.
    Expectation: Match torch.float_power.
    """
    np.random.seed(55)
    x_np = np.array(1.7, dtype=np.float32)
    y_np = np.array(2.1, dtype=np.float32)
    pt_x = torch.tensor(x_np, dtype=torch.float32)
    pt_y = torch.tensor(y_np, dtype=torch.float32)
    assert pt_x.ndim == 0 and pt_y.ndim == 0
    expect = torch_float_power_forward(pt_x, pt_y)
    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        out = float_power_forward_tt(ms_x, ms_y)
        gx, gy = float_power_backward_tt(ms_x, ms_y)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        out = _jit_fwd_tt()(ms_x, ms_y)
        gx, gy = _jit_bwd_tt()(ms_x, ms_y)
    allclose_fp64(out, expect, equal_nan=True)
    grad = torch.ones_like(expect, dtype=torch.float64)
    egx, egy = torch_grad_tensor_tensor(pt_x, pt_y, grad)
    allclose_grad(egx, gx, equal_nan=True)
    allclose_grad(egy, gy, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('rank', list(range(1, 9)))
def test_float_power_ranks_1d_to_8d(mode, rank):
    """
    Feature: Same-shape float_power from rank 1 to 8.
    Description: Elementwise positive tensors.
    Expectation: Match torch.
    """
    np.random.seed(47)
    shape = tuple(max(2, i % 4 + 1) for i in range(rank))
    x_np = generate_random_positive(shape, np.float32)
    y_np = generate_random_positive(shape, np.float32)
    pt_x = torch.tensor(x_np, dtype=torch.float32)
    pt_y = torch.tensor(y_np, dtype=torch.float32)
    expect = torch_float_power_forward(pt_x, pt_y)
    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        out = float_power_forward_tt(ms_x, ms_y)
        gx, gy = float_power_backward_tt(ms_x, ms_y)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        out = _jit_fwd_tt()(ms_x, ms_y)
        gx, gy = _jit_bwd_tt()(ms_x, ms_y)
    allclose_fp64(out, expect, equal_nan=True)
    grad = torch.ones_like(expect, dtype=torch.float64)
    egx, egy = torch_grad_tensor_tensor(pt_x, pt_y, grad)
    allclose_grad(egx, gx, equal_nan=True)
    allclose_grad(egy, gy, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_float_power_empty_tensor(mode):
    """
    Feature: Empty tensors with broadcast-compatible shapes.
    Description: (0, 3) base and (1, 3) exponent.
    Expectation: Match torch.
    """
    x_np = np.empty((0, 3), dtype=np.float32)
    y_np = np.ones((1, 3), dtype=np.float32)
    pt_x = torch.tensor(x_np, dtype=torch.float32)
    pt_y = torch.tensor(y_np, dtype=torch.float32)
    expect = torch_float_power_forward(pt_x, pt_y)
    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        out = float_power_forward_tt(ms_x, ms_y)
        gx, gy = float_power_backward_tt(ms_x, ms_y)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        out = _jit_fwd_tt()(ms_x, ms_y)
        gx, gy = _jit_bwd_tt()(ms_x, ms_y)
    allclose_fp64(out, expect, equal_nan=True)
    grad = torch.ones_like(expect, dtype=torch.float64)
    egx, egy = torch_grad_tensor_tensor(pt_x, pt_y, grad)
    allclose_grad(egx, gx, equal_nan=True)
    allclose_grad(egy, gy, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_float_power_special_inf_nan(mode):
    """
    Feature: inf and nan in operands.
    Description: Align with torch.float_power and equal_nan.
    Expectation: Forward and backward match torch.
    """
    for x_np, y_np in [
        (np.array([[2.0, np.inf]], dtype=np.float32),
         np.array([[1.5, 2.0]], dtype=np.float32)),
        (np.array([[2.0, 3.0]], dtype=np.float32),
         np.array([[1.0, np.nan]], dtype=np.float32)),
    ]:
        pt_x = torch.tensor(x_np, dtype=torch.float32)
        pt_y = torch.tensor(y_np, dtype=torch.float32)
        expect = torch_float_power_forward(pt_x, pt_y)
        ms_x = ms.Tensor(x_np)
        ms_y = ms.Tensor(y_np)
        if mode == 'pynative':
            context.set_context(mode=ms.PYNATIVE_MODE)
            out = float_power_forward_tt(ms_x, ms_y)
            gx, gy = float_power_backward_tt(ms_x, ms_y)
        else:
            context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
            out = _jit_fwd_tt()(ms_x, ms_y)
            gx, gy = _jit_bwd_tt()(ms_x, ms_y)
        allclose_fp64(out, expect, equal_nan=True)
        grad = torch.ones_like(expect, dtype=torch.float64)
        egx, egy = torch_grad_tensor_tensor(pt_x, pt_y, grad)
        allclose_grad(egx, gx, equal_nan=True)
        allclose_grad(egy, gy, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_float_power_non_contiguous(mode):
    """
    Feature: Non-contiguous tensor inputs via mint.transpose.
    Description: Gradients aligned on base storage like PyTorch.
    Expectation: Match torch after layout fix for MS grads.
    """
    np.random.seed(48)
    x_np = generate_random_positive((2, 3, 5, 4), np.float32)
    y_np = generate_random_positive((2, 3, 5, 4), np.float32)
    ms_x_nc = mint.transpose(ms.Tensor(x_np), 2, 3)
    ms_y_nc = mint.transpose(ms.Tensor(y_np), 2, 3)
    pt_xb = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    pt_yb = torch.tensor(y_np, dtype=torch.float32, requires_grad=True)
    pt_x_nc = pt_xb.transpose(2, 3)
    pt_y_nc = pt_yb.transpose(2, 3)
    assert not ms_x_nc.is_contiguous()
    assert not ms_y_nc.is_contiguous()
    expect = torch_float_power_forward(pt_x_nc, pt_y_nc)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        out = float_power_forward_tt(ms_x_nc, ms_y_nc)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        out = _jit_fwd_tt()(ms_x_nc, ms_y_nc)
    allclose_fp64(out, expect, equal_nan=True)
    grad = torch.ones_like(expect, dtype=torch.float64)
    expect.backward(grad)
    egx_base = pt_xb.grad.detach().numpy()
    egy_base = pt_yb.grad.detach().numpy()
    if mode == 'pynative':
        gx, gy = float_power_backward_tt(ms_x_nc, ms_y_nc)
    else:
        gx, gy = _jit_bwd_tt()(ms_x_nc, ms_y_nc)
    gx_b = np.transpose(gx.asnumpy(), (0, 1, 3, 2))
    gy_b = np.transpose(gy.asnumpy(), (0, 1, 3, 2))
    allclose_nparray(
        egx_base.astype(np.float64),
        gx_b.astype(np.float64),
        equal_nan=True,
    )
    allclose_nparray(
        egy_base.astype(np.float64),
        gy_b.astype(np.float64),
        equal_nan=True,
    )


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_float_power_bf16(mode):
    """
    Feature: bfloat16 inputs.
    Description: Compare forward in float64; grads via float32 cast.
    Expectation: Match torch.float_power.
    """
    np.random.seed(49)
    x_np = generate_random_positive((2, 3, 4), np.float32)
    y_np = generate_random_positive((2, 3, 4), np.float32)
    ms_x = ms.Tensor(x_np, dtype=ms.bfloat16)
    ms_y = ms.Tensor(y_np, dtype=ms.bfloat16)
    pt_x = torch.tensor(x_np, dtype=torch.bfloat16, requires_grad=True)
    pt_y = torch.tensor(y_np, dtype=torch.bfloat16, requires_grad=True)
    expect = torch_float_power_forward(pt_x, pt_y)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        out = float_power_forward_tt(ms_x, ms_y)
        gx, gy = float_power_backward_tt(ms_x, ms_y)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        out = _jit_fwd_tt()(ms_x, ms_y)
        gx, gy = _jit_bwd_tt()(ms_x, ms_y)
    allclose_nparray(
        expect.detach().double().numpy(),
        out.asnumpy().astype(np.float64),
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    grad = torch.ones_like(expect, dtype=torch.float64)
    expect.backward(grad)
    allclose_nparray(
        pt_x.grad.detach().float().numpy(),
        gx.float().asnumpy(),
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    allclose_nparray(
        pt_y.grad.detach().float().numpy(),
        gy.float().asnumpy(),
        rtol=0,
        atol=0,
        equal_nan=True,
    )


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_float_power_dynamic_shape(mode):
    """
    Feature: Two 3D shapes under same jit entry in KBK.
    Description: Run two different 3D input shapes in pynative/KBK and compare forward/backward with torch.
    Expectation: Match torch for each shape.
    """
    np.random.seed(50)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    for shape in [(2, 4, 5), (3, 2, 6)]:
        x_np = generate_random_positive(shape, np.float32)
        y_np = generate_random_positive(shape, np.float32)
        pt_x = torch.tensor(x_np, dtype=torch.float32)
        pt_y = torch.tensor(y_np, dtype=torch.float32)
        expect = torch_float_power_forward(pt_x, pt_y)
        ms_x = ms.Tensor(x_np)
        ms_y = ms.Tensor(y_np)
        if mode == 'pynative':
            out = float_power_forward_tt(ms_x, ms_y)
            gx, gy = float_power_backward_tt(ms_x, ms_y)
        else:
            out = _jit_fwd_tt()(ms_x, ms_y)
            gx, gy = _jit_bwd_tt()(ms_x, ms_y)
        allclose_fp64(out, expect, equal_nan=True)
        grad = torch.ones_like(expect, dtype=torch.float64)
        egx, egy = torch_grad_tensor_tensor(pt_x, pt_y, grad)
        allclose_grad(egx, gx, equal_nan=True)
        allclose_grad(egy, gy, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_float_power_dynamic_rank(mode):
    """
    Feature: 2D vs 3D same-parameter path.
    Description: Reuse one execution path for 2D and 3D inputs and verify forward/backward results.
    Expectation: Match torch.
    """
    np.random.seed(51)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    for shape in [(4, 5), (2, 3, 4)]:
        x_np = generate_random_positive(shape, np.float32)
        y_np = generate_random_positive(shape, np.float32)
        pt_x = torch.tensor(x_np, dtype=torch.float32)
        pt_y = torch.tensor(y_np, dtype=torch.float32)
        expect = torch_float_power_forward(pt_x, pt_y)
        ms_x = ms.Tensor(x_np)
        ms_y = ms.Tensor(y_np)
        if mode == 'pynative':
            out = float_power_forward_tt(ms_x, ms_y)
            gx, gy = float_power_backward_tt(ms_x, ms_y)
        else:
            out = _jit_fwd_tt()(ms_x, ms_y)
            gx, gy = _jit_bwd_tt()(ms_x, ms_y)
        allclose_fp64(out, expect, equal_nan=True)
        grad = torch.ones_like(expect, dtype=torch.float64)
        egx, egy = torch_grad_tensor_tensor(pt_x, pt_y, grad)
        allclose_grad(egx, gx, equal_nan=True)
        allclose_grad(egy, gy, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_float_power_value_range(mode):
    """
    Feature: Mixed magnitude inputs (SKILL value range).
    Description: Use small/large positive values to validate numerical stability in forward and backward.
    Expectation: Match torch with rtol=0 atol=0 on float64.
    """
    x_np = np.array([[1e-3, 1e2, 5.0]], dtype=np.float32)
    y_np = np.array([[2.0, 0.5, 1.5]], dtype=np.float32)
    pt_x = torch.tensor(x_np, dtype=torch.float32)
    pt_y = torch.tensor(y_np, dtype=torch.float32)
    expect = torch_float_power_forward(pt_x, pt_y)
    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        out = float_power_forward_tt(ms_x, ms_y)
        gx, gy = float_power_backward_tt(ms_x, ms_y)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        out = _jit_fwd_tt()(ms_x, ms_y)
        gx, gy = _jit_bwd_tt()(ms_x, ms_y)
    allclose_nparray(
        expect.detach().numpy().astype(np.float64),
        out.asnumpy().astype(np.float64),
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    grad = torch.ones_like(expect, dtype=torch.float64)
    egx, egy = torch_grad_tensor_tensor(pt_x, pt_y, grad)
    allclose_grad(egx, gx, equal_nan=True)
    allclose_grad(egy, gy, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_float_power_vmap(mode, batch_size):
    """
    Feature: vmap over batch dimension for tensor-tensor float_power.
    Description: Apply vmap on batch sizes 8/16/32/64/128 and compare batched forward/backward with torch.
    Expectation: Match per-batch torch.float_power; backward via grad.
    """
    np.random.seed(52)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (batch_size, 2, 3)
    x_np = generate_random_positive(shape, np.float32)
    y_np = generate_random_positive(shape, np.float32)
    torch_x = torch.tensor(x_np, dtype=torch.float32)
    torch_y = torch.tensor(y_np, dtype=torch.float32)
    expect = torch.stack([
        torch_float_power_forward(torch_x[i], torch_y[i])
        for i in range(batch_size)])
    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)

    def vmap_fn(a, b):
        return mint.float_power(a, b)

    vm = vmap(vmap_fn, in_axes=(0, 0))
    if mode == 'KBK':
        vm = jit(vm, backend="ms_backend", jit_level="O0")
    out = vm(ms_x, ms_y)
    allclose_nparray(
        expect.detach().numpy().astype(np.float32),
        out.asnumpy().astype(np.float32),
        equal_nan=True,
    )
    grad_np = np.ones(expect.shape, dtype=np.float64)
    expect_gx = []
    expect_gy = []
    for i in range(batch_size):
        xi = torch.tensor(x_np[i], requires_grad=True)
        yi = torch.tensor(y_np[i], requires_grad=True)
        torch_float_power_forward(xi, yi).backward(
            torch.tensor(grad_np[i], dtype=torch.float64))
        expect_gx.append(xi.grad.detach().numpy())
        expect_gy.append(yi.grad.detach().numpy())
    stack_gx = np.stack(expect_gx)
    stack_gy = np.stack(expect_gy)

    def forward_sum(a, b):
        return vm(a, b).sum()

    def vmap_grad(a, b):
        return ops.grad(forward_sum, (0, 1))(a, b)

    vgf = vmap_grad
    if mode == 'KBK':
        vgf = jit(vmap_grad, backend="ms_backend", jit_level="O0")
    gx, gy = vgf(ms_x, ms_y)
    allclose_nparray(
        stack_gx.astype(np.float64),
        gx.asnumpy().astype(np.float64),
        equal_nan=True,
    )
    allclose_nparray(
        stack_gy.astype(np.float64),
        gy.asnumpy().astype(np.float64),
        equal_nan=True,
    )


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_float_power_tensor_method(mode):
    """
    Feature: Tensor.float_power vs mint.float_power.
    Description: Method forward in PyNative; mint path full backward both modes.
    Expectation: Match torch.
    """
    np.random.seed(53)
    x_np = generate_random_positive((2, 4), np.float32)
    y_np = generate_random_positive((2, 4), np.float32)
    pt_x = torch.tensor(x_np, dtype=torch.float32)
    pt_y = torch.tensor(y_np, dtype=torch.float32)
    expect = torch_float_power_forward(pt_x, pt_y)
    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        out_m = float_power_forward_tt(ms_x, ms_y)
        gx, gy = float_power_backward_tt(ms_x, ms_y)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        out_m = _jit_fwd_tt()(ms_x, ms_y)
        gx, gy = _jit_bwd_tt()(ms_x, ms_y)
    allclose_fp64(out_m, expect, equal_nan=True)
    grad = torch.ones_like(expect, dtype=torch.float64)
    egx, egy = torch_grad_tensor_tensor(pt_x, pt_y, grad)
    allclose_grad(egx, gx, equal_nan=True)
    allclose_grad(egy, gy, equal_nan=True)
    context.set_context(mode=ms.PYNATIVE_MODE)
    out_method = ms_x.float_power(ms_y)
    allclose_fp64(out_method, expect, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_float_power_mixed_dtype_inputs(mode):
    """
    Feature: Different dtypes for base and exponent tensors.
    Description: float32 base, float64 exponent; torch baseline.
    Expectation: Forward and backward match torch.
    """
    np.random.seed(54)
    x_np = generate_random_positive((2, 3), np.float32)
    y_np = generate_random_positive((2, 3), np.float64)
    pt_x = torch.tensor(x_np, dtype=torch.float32)
    pt_y = torch.tensor(y_np, dtype=torch.float64)
    expect = torch_float_power_forward(pt_x, pt_y)
    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        out = float_power_forward_tt(ms_x, ms_y)
        gx, gy = float_power_backward_tt(ms_x, ms_y)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        out = _jit_fwd_tt()(ms_x, ms_y)
        gx, gy = _jit_bwd_tt()(ms_x, ms_y)
    allclose_fp64(out, expect, equal_nan=True)
    grad = torch.ones_like(expect, dtype=torch.float64)
    egx, egy = torch_grad_tensor_tensor(pt_x, pt_y, grad)
    allclose_grad(egx, gx, equal_nan=True)
    allclose_grad(egy, gy, equal_nan=True)
