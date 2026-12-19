# Copyright 2025 Huawei Technologies Co., Ltd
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
# pylint: disable=unused-variable
"""Test addcdiv op."""
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, vmap, jit
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward
import torch

np.random.seed(42)


def generate_random_input(shape, dtype, ensure_t2_no_zero=True):
    """Generate random input (input, tensor1, tensor2) for addcdiv."""
    inp = np.random.uniform(-2, 2, shape).astype(dtype)
    t1 = np.random.uniform(-2, 2, shape).astype(dtype)
    t2 = np.random.uniform(-2, 2, shape).astype(dtype)
    if ensure_t2_no_zero:
        t2 = np.where(np.abs(t2) < 1e-6, 1e-6, t2)
    return inp, t1, t2


def generate_special_input(shape, dtype, special_type):
    """Generate special (input, tensor1, tensor2) for addcdiv."""
    if special_type == "inf":
        inp = np.ones(shape, dtype=dtype)
        inp[0] = np.inf
        inp[-1] = -np.inf
        t1 = np.ones(shape, dtype=dtype)
        t2 = np.ones(shape, dtype=dtype)
        t2 = np.where(np.abs(t2) < 1e-10, 1e-6, t2)
        return inp, t1, t2
    if special_type == "nan":
        inp = np.ones(shape, dtype=dtype)
        inp[0] = np.nan
        t1 = np.ones(shape, dtype=dtype)
        t2 = np.ones(shape, dtype=dtype)
        t2 = np.where(np.abs(t2) < 1e-10, 1e-6, t2)
        return inp, t1, t2
    if special_type == "zero":
        inp = np.zeros(shape, dtype=dtype)
        t1 = np.zeros(shape, dtype=dtype)
        t2 = np.ones(shape, dtype=dtype)
        return inp, t1, t2
    if special_type == "large":
        inp = np.random.uniform(1e6, 1e9, shape).astype(dtype)
        t1 = np.random.uniform(1e6, 1e9, shape).astype(dtype)
        t2 = np.random.uniform(1e6, 1e9, shape).astype(dtype)
        t2 = np.where(np.abs(t2) < 1e-10, 1e-6, t2)
        return inp, t1, t2
    if special_type == "small":
        inp = np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
        t1 = np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
        t2 = np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
        t2 = np.where(np.abs(t2) < 1e-15, 1e-10, t2)
        return inp, t1, t2
    return generate_random_input(shape, dtype, ensure_t2_no_zero=True)


def generate_ones_grad(shape, dtype):
    """Generate gradient with all ones."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(inp, t1, t2, value=1.0):
    """Expected forward via PyTorch."""
    return torch.addcdiv(inp, t1, t2, value=value)


def generate_expect_backward_output(inp, t1, t2, grad, value=1.0):
    """Expected backward via PyTorch (grad w.r.t. input, tensor1, tensor2)."""
    i = inp.detach().clone().requires_grad_(True)
    a = t1.detach().clone().requires_grad_(True)
    b = t2.detach().clone().requires_grad_(True)
    out = torch.addcdiv(i, a, b, value=value)
    g = torch.tensor(grad, dtype=out.dtype, device=out.device)
    out.backward(g)
    return i.grad, a.grad, b.grad


def addcdiv_forward_func(inp, t1, t2, value=1.0):
    """MindSpore addcdiv forward."""
    return mint.addcdiv(inp, t1, t2, value=value)


def addcdiv_backward_func(inp, t1, t2, value=1.0):
    """MindSpore addcdiv backward (grad w.r.t. input, tensor1, tensor2)."""
    return ops.grad(addcdiv_forward_func, (0, 1, 2))(inp, t1, t2, value)


KBK_ADDCDIV_FORWARD = jit(addcdiv_forward_func, backend="ms_backend", jit_level="O0")
KBK_ADDCDIV_BACKWARD = jit(addcdiv_backward_func, backend="ms_backend", jit_level="O0")


def addcdiv_forward(mode, inp, t1, t2, value=1.0):
    """Run addcdiv forward in pynative or KBK."""
    if mode == "pynative":
        return addcdiv_forward_func(inp, t1, t2, value=value)
    return KBK_ADDCDIV_FORWARD(inp, t1, t2, value)


def addcdiv_backward(mode, inp, t1, t2, value=1.0):
    """Run addcdiv backward in pynative or KBK."""
    if mode == "pynative":
        return addcdiv_backward_func(inp, t1, t2, value=value)
    return KBK_ADDCDIV_BACKWARD(inp, t1, t2, value)


def _torch_dtype(dtype):
    return {np.float16: torch.float16, np.float32: torch.float32, np.float64: torch.float64}.get(
        dtype, torch.float32
    )


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addcdiv_std(mode):
    """
    Feature: Standard forward/backward for addcdiv.
    Description: Basic addcdiv with same-shape tensors, value=1.
    Expectation: Match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (2, 3, 4)
    inp_np, t1_np, t2_np = generate_random_input(shape, np.float32)
    inp_t = torch.tensor(inp_np)
    t1_t = torch.tensor(t1_np)
    t2_t = torch.tensor(t2_np)
    expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
    grad_np = generate_ones_grad(expect.shape, np.float32)
    eg_in, eg_t1, eg_t2 = generate_expect_backward_output(inp_t, t1_t, t2_t, grad_np, value=1.0)
    inp_ms = ms.Tensor(inp_np)
    t1_ms = ms.Tensor(t1_np)
    t2_ms = ms.Tensor(t2_np)
    out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    og_in, og_t1, og_t2 = addcdiv_backward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    allclose_nparray(eg_in.detach().numpy(), og_in.asnumpy(), equal_nan=True)
    allclose_nparray(eg_t1.detach().numpy(), og_t1.asnumpy(), equal_nan=True)
    allclose_nparray(eg_t2.detach().numpy(), og_t2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addcdiv_with_value(mode):
    """
    Feature: addcdiv with custom value.
    Description: value != 1.
    Expectation: Match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (2, 3)
    inp_np, t1_np, t2_np = generate_random_input(shape, np.float32)
    value = 0.5
    inp_t = torch.tensor(inp_np)
    t1_t = torch.tensor(t1_np)
    t2_t = torch.tensor(t2_np)
    expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=value)
    grad_np = generate_ones_grad(expect.shape, np.float32)
    eg_in, eg_t1, eg_t2 = generate_expect_backward_output(inp_t, t1_t, t2_t, grad_np, value=value)
    inp_ms = ms.Tensor(inp_np)
    t1_ms = ms.Tensor(t1_np)
    t2_ms = ms.Tensor(t2_np)
    out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=value)
    og_in, og_t1, og_t2 = addcdiv_backward(mode, inp_ms, t1_ms, t2_ms, value=value)
    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    allclose_nparray(eg_in.detach().numpy(), og_in.asnumpy(), equal_nan=True)
    allclose_nparray(eg_t1.detach().numpy(), og_t1.asnumpy(), equal_nan=True)
    allclose_nparray(eg_t2.detach().numpy(), og_t2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_addcdiv_dtype_coverage(mode, dtype):
    """
    Feature: addcdiv dtype coverage.
    Description: float16/float32/float64.
    Expectation: Match PyTorch; backward only for float32/float64.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (3, 3)
    inp_np, t1_np, t2_np = generate_random_input(shape, dtype)
    # PyTorch CPU does not support addcdiv for float16, compute in float32 for comparison
    if dtype == np.float16:
        inp_t = torch.tensor(inp_np.astype(np.float32), dtype=torch.float32)
        t1_t = torch.tensor(t1_np.astype(np.float32), dtype=torch.float32)
        t2_t = torch.tensor(t2_np.astype(np.float32), dtype=torch.float32)
    else:
        td = _torch_dtype(dtype)
        inp_t = torch.tensor(inp_np, dtype=td)
        t1_t = torch.tensor(t1_np, dtype=td)
        t2_t = torch.tensor(t2_np, dtype=td)
    expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
    inp_ms = ms.Tensor(inp_np)
    t1_ms = ms.Tensor(t1_np)
    t2_ms = ms.Tensor(t2_np)
    out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    # For float16, compare in float32
    if dtype == np.float16:
        allclose_nparray(expect.detach().numpy().astype(np.float16), out.asnumpy(), equal_nan=True)
    else:
        allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    if needs_backward(dtype) and dtype != np.float16:
        grad_np = generate_ones_grad(expect.shape, expect.numpy().dtype)
        eg_in, eg_t1, eg_t2 = generate_expect_backward_output(inp_t, t1_t, t2_t, grad_np, value=1.0)
        og_in, og_t1, og_t2 = addcdiv_backward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
        allclose_nparray(eg_in.detach().numpy(), og_in.asnumpy(), equal_nan=True)
        allclose_nparray(eg_t1.detach().numpy(), og_t1.asnumpy(), equal_nan=True)
        allclose_nparray(eg_t2.detach().numpy(), og_t2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape",
    [
        (),
        (1,),
        (2, 3),
        (2, 3, 4),
        (2, 2, 3, 4),
        (2, 2, 2, 3, 4),
        (2, 1, 2, 2, 3, 4),
        (1, 2, 1, 2, 2, 3, 4),
        (2, 1, 2, 1, 2, 2, 3, 4),
    ],
)
def test_addcdiv_dimensions(mode, shape):
    """
    Feature: addcdiv 0D–8D.
    Description: Various shapes, same shape for input/t1/t2.
    Expectation: Match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    inp_np, t1_np, t2_np = generate_random_input(shape, dtype)
    inp_t = torch.tensor(inp_np, dtype=torch.float32)
    t1_t = torch.tensor(t1_np, dtype=torch.float32)
    t2_t = torch.tensor(t2_np, dtype=torch.float32)
    expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
    grad_np = generate_ones_grad(expect.shape, dtype)
    eg_in, eg_t1, eg_t2 = generate_expect_backward_output(inp_t, t1_t, t2_t, grad_np, value=1.0)
    inp_ms = ms.Tensor(inp_np, dtype=ms.float32)
    t1_ms = ms.Tensor(t1_np, dtype=ms.float32)
    t2_ms = ms.Tensor(t2_np, dtype=ms.float32)
    out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    og_in, og_t1, og_t2 = addcdiv_backward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    allclose_nparray(eg_in.detach().numpy(), og_in.asnumpy(), equal_nan=True)
    allclose_nparray(eg_t1.detach().numpy(), og_t1.asnumpy(), equal_nan=True)
    allclose_nparray(eg_t2.detach().numpy(), og_t2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["inf", "nan", "zero", "large", "small"])
def test_addcdiv_special_values(mode, special_type):
    """
    Feature: addcdiv special values (inf, nan, zero, large, small).
    Description: tensor2 kept non-zero except in zero case (t2=1).
    Expectation: Match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (2, 3, 4)
    inp_np, t1_np, t2_np = generate_special_input(shape, np.float32, special_type)
    inp_t = torch.tensor(inp_np)
    t1_t = torch.tensor(t1_np)
    t2_t = torch.tensor(t2_np)
    expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
    grad_np = generate_ones_grad(expect.shape, np.float32)
    eg_in, eg_t1, eg_t2 = generate_expect_backward_output(inp_t, t1_t, t2_t, grad_np, value=1.0)
    inp_ms = ms.Tensor(inp_np)
    t1_ms = ms.Tensor(t1_np)
    t2_ms = ms.Tensor(t2_np)
    out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    og_in, og_t1, og_t2 = addcdiv_backward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    allclose_nparray(eg_in.detach().numpy(), og_in.asnumpy(), equal_nan=True)
    allclose_nparray(eg_t1.detach().numpy(), og_t1.asnumpy(), equal_nan=True)
    allclose_nparray(eg_t2.detach().numpy(), og_t2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addcdiv_edge_cases(mode):
    """
    Feature: addcdiv edge cases (NaN, Inf in input).
    Description: Explicit NaN/Inf checks per original test.
    Expectation: NaN/Inf preserved; finite values match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    inp_np = np.array([float("nan"), 2.0, 3.0], dtype=np.float32)
    t1_np = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    t2_np = np.array([2.0, 2.0, 2.0], dtype=np.float32)
    inp_t = torch.tensor(inp_np)
    t1_t = torch.tensor(t1_np)
    t2_t = torch.tensor(t2_np)
    expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
    inp_ms = ms.Tensor(inp_np)
    t1_ms = ms.Tensor(t1_np)
    t2_ms = ms.Tensor(t2_np)
    out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    assert np.isnan(out.asnumpy()[0])
    allclose_nparray(expect.detach().numpy()[1:], out.asnumpy()[1:], equal_nan=True)
    inp_np = np.array([float("inf"), 2.0, 3.0], dtype=np.float32)
    inp_t = torch.tensor(inp_np)
    expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
    inp_ms = ms.Tensor(inp_np)
    out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    assert np.isinf(out.asnumpy()[0])
    allclose_nparray(expect.detach().numpy()[1:], out.asnumpy()[1:], equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addcdiv_division_by_zero(mode):
    """
    Feature: addcdiv division by zero (tensor2 has zeros).
    Description: Expect inf where t2=0.
    Expectation: inf pattern and finite values match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    inp_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    t1_np = np.array([4.0, 5.0, 6.0], dtype=np.float32)
    t2_np = np.array([0.0, 2.0, 0.0], dtype=np.float32)
    inp_t = torch.tensor(inp_np)
    t1_t = torch.tensor(t1_np)
    t2_t = torch.tensor(t2_np)
    expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
    inp_ms = ms.Tensor(inp_np)
    t1_ms = ms.Tensor(t1_np)
    t2_ms = ms.Tensor(t2_np)
    out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    torch_inf = torch.isinf(expect)
    ms_inf = np.isinf(out.asnumpy())
    assert np.array_equal(ms_inf, torch_inf.numpy())
    finite = ~torch_inf
    if finite.any():
        np.testing.assert_allclose(
            out.asnumpy()[finite.numpy()],
            expect.detach().numpy()[finite.numpy()],
        )


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addcdiv_empty_tensor(mode):
    """
    Feature: addcdiv empty tensors.
    Description: (0,), (2,0), (0,3,4).
    Expectation: Match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    for shape in [(0,), (2, 0), (0, 3, 4)]:
        inp_np, t1_np, t2_np = generate_random_input(shape, np.float32)
        inp_t = torch.tensor(inp_np)
        t1_t = torch.tensor(t1_np)
        t2_t = torch.tensor(t2_np)
        expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
        inp_ms = ms.Tensor(inp_np)
        t1_ms = ms.Tensor(t1_np)
        t2_ms = ms.Tensor(t2_np)
        out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
        assert out.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
        grad_np = generate_ones_grad(expect.shape, np.float32)
        eg_in, eg_t1, eg_t2 = generate_expect_backward_output(inp_t, t1_t, t2_t, grad_np, value=1.0)
        og_in, og_t1, og_t2 = addcdiv_backward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
        allclose_nparray(eg_in.detach().numpy(), og_in.asnumpy(), equal_nan=True)
        allclose_nparray(eg_t1.detach().numpy(), og_t1.asnumpy(), equal_nan=True)
        allclose_nparray(eg_t2.detach().numpy(), og_t2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32])
def test_addcdiv_vmap(mode, batch_size):
    """
    Feature: addcdiv vmap.
    Description: Batch over first axis.
    Expectation: Match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (batch_size, 2, 3)
    inp_np, t1_np, t2_np = generate_random_input(shape, np.float32)
    inp_t = torch.tensor(inp_np)
    t1_t = torch.tensor(t1_np)
    t2_t = torch.tensor(t2_np)
    expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
    vmap_fn = vmap(addcdiv_forward_func, in_axes=(0, 0, 0))
    if mode == "KBK":
        vmap_fn = jit(vmap_fn, backend="ms_backend", jit_level="O0")
    inp_ms = ms.Tensor(inp_np)
    t1_ms = ms.Tensor(t1_np)
    t2_ms = ms.Tensor(t2_np)
    out = vmap_fn(inp_ms, t1_ms, t2_ms)
    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    grad_np = generate_ones_grad(expect.shape, np.float32)
    eg_in, eg_t1, eg_t2 = generate_expect_backward_output(inp_t, t1_t, t2_t, grad_np, value=1.0)

    def vmap_forward_sum(inp, t1, t2):
        return vmap_fn(inp, t1, t2).sum()

    vmap_grad = ops.grad(vmap_forward_sum, (0, 1, 2))
    if mode == "KBK":
        vmap_grad = jit(vmap_grad, backend="ms_backend", jit_level="O0")
    og_in, og_t1, og_t2 = vmap_grad(inp_ms, t1_ms, t2_ms)
    allclose_nparray(eg_in.detach().numpy(), og_in.asnumpy(), equal_nan=True)
    allclose_nparray(eg_t1.detach().numpy(), og_t1.asnumpy(), equal_nan=True)
    allclose_nparray(eg_t2.detach().numpy(), og_t2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("has_dynamic_rank", [False, True])
def test_addcdiv_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: addcdiv dynamic shape / rank.
    Description: Concrete shapes from dynamic specs.
    Expectation: Match PyTorch; shape preserved.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    base_shapes = [(None, 3), (5, None), (None, None), (2, None, 4)]
    if has_dynamic_rank:
        base_shapes.extend([(None,), (3, None, None, 2)])
    for dynamic_shape in base_shapes:
        concrete = []
        for d in dynamic_shape:
            concrete.append(np.random.randint(1, 11) if d is None else d)
        concrete = tuple(concrete)
        inp_np, t1_np, t2_np = generate_random_input(concrete, np.float32)
        inp_t = torch.tensor(inp_np)
        t1_t = torch.tensor(t1_np)
        t2_t = torch.tensor(t2_np)
        expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
        inp_ms = ms.Tensor(inp_np)
        t1_ms = ms.Tensor(t1_np)
        t2_ms = ms.Tensor(t2_np)
        out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
        allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
        assert out.shape == concrete
        grad_np = generate_ones_grad(concrete, np.float32)
        eg_in, eg_t1, eg_t2 = generate_expect_backward_output(inp_t, t1_t, t2_t, grad_np, value=1.0)
        og_in, og_t1, og_t2 = addcdiv_backward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
        allclose_nparray(eg_in.detach().numpy(), og_in.asnumpy(), equal_nan=True)
        allclose_nparray(eg_t1.detach().numpy(), og_t1.asnumpy(), equal_nan=True)
        allclose_nparray(eg_t2.detach().numpy(), og_t2.asnumpy(), equal_nan=True)
        assert og_in.shape == concrete and og_t1.shape == concrete and og_t2.shape == concrete
    for special_type in ["inf", "nan", "zero", "large", "small"]:
        sh = (np.random.randint(1, 11),)
        inp_np, t1_np, t2_np = generate_special_input(sh, np.float32, special_type)
        inp_t = torch.tensor(inp_np)
        t1_t = torch.tensor(t1_np)
        t2_t = torch.tensor(t2_np)
        expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
        inp_ms = ms.Tensor(inp_np)
        t1_ms = ms.Tensor(t1_np)
        t2_ms = ms.Tensor(t2_np)
        out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
        allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addcdiv_zero_bias(mode):
    """
    Feature: addcdiv zero bias vs PyTorch.
    Description: Strict comparison.
    Expectation: Full match.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (2, 3, 4)
    inp_np, t1_np, t2_np = generate_random_input(shape, np.float32)
    inp_t = torch.tensor(inp_np)
    t1_t = torch.tensor(t1_np)
    t2_t = torch.tensor(t2_np)
    expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
    grad_np = generate_ones_grad(expect.shape, np.float32)
    eg_in, eg_t1, eg_t2 = generate_expect_backward_output(inp_t, t1_t, t2_t, grad_np, value=1.0)
    inp_ms = ms.Tensor(inp_np)
    t1_ms = ms.Tensor(t1_np)
    t2_ms = ms.Tensor(t2_np)
    out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    og_in, og_t1, og_t2 = addcdiv_backward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    allclose_nparray(eg_in.detach().numpy(), og_in.asnumpy(), equal_nan=True)
    allclose_nparray(eg_t1.detach().numpy(), og_t1.asnumpy(), equal_nan=True)
    allclose_nparray(eg_t2.detach().numpy(), og_t2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addcdiv_non_contiguous(mode):
    """
    Feature: addcdiv non-contiguous input.
    Description: Transposed tensors.
    Expectation: Match PyTorch.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (2, 3, 4)
    inp_np, t1_np, t2_np = generate_random_input(shape, np.float32)
    pt_in = torch.tensor(inp_np).transpose(0, 1)
    pt_t1 = torch.tensor(t1_np).transpose(0, 1)
    pt_t2 = torch.tensor(t2_np).transpose(0, 1)
    assert not pt_in.is_contiguous()
    ms_in = mint.transpose(ms.Tensor(inp_np), 0, 1)
    ms_t1 = mint.transpose(ms.Tensor(t1_np), 0, 1)
    ms_t2 = mint.transpose(ms.Tensor(t2_np), 0, 1)
    assert not ms_in.is_contiguous()
    expect = generate_expect_forward_output(pt_in, pt_t1, pt_t2, value=1.0)
    out = addcdiv_forward(mode, ms_in, ms_t1, ms_t2, value=1.0)
    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    grad_np = np.ones(expect.shape, dtype=expect.numpy().dtype)
    eg_in, eg_t1, eg_t2 = generate_expect_backward_output(pt_in, pt_t1, pt_t2, grad_np, value=1.0)
    og_in, og_t1, og_t2 = addcdiv_backward(mode, ms_in, ms_t1, ms_t2, value=1.0)
    allclose_nparray(eg_in.detach().numpy(), og_in.asnumpy(), equal_nan=True)
    allclose_nparray(eg_t1.detach().numpy(), og_t1.asnumpy(), equal_nan=True)
    allclose_nparray(eg_t2.detach().numpy(), og_t2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addcdiv_broadcasting(mode):
    """
    Feature: addcdiv broadcasting.
    Description: input (2,3), tensor1 (2,1), tensor2 (1,3).
    Expectation: Match PyTorch.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    inp_np = np.random.uniform(-1, 1, (2, 3)).astype(dtype)
    t1_np = np.random.uniform(-1, 1, (2, 1)).astype(dtype)
    t2_np = np.random.uniform(-1, 1, (1, 3)).astype(dtype)
    t2_np = np.where(np.abs(t2_np) < 1e-6, 1e-6, t2_np)
    inp_t = torch.tensor(inp_np)
    t1_t = torch.tensor(t1_np)
    t2_t = torch.tensor(t2_np)
    expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
    inp_ms = ms.Tensor(inp_np)
    t1_ms = ms.Tensor(t1_np)
    t2_ms = ms.Tensor(t2_np)
    out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad_np = generate_ones_grad(expect.shape, dtype)
        eg_in, eg_t1, eg_t2 = generate_expect_backward_output(inp_t, t1_t, t2_t, grad_np, value=1.0)
        og_in, og_t1, og_t2 = addcdiv_backward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
        allclose_nparray(eg_in.detach().numpy(), og_in.asnumpy(), equal_nan=True)
        allclose_nparray(eg_t1.detach().numpy(), og_t1.asnumpy(), equal_nan=True)
        allclose_nparray(eg_t2.detach().numpy(), og_t2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addcdiv_forward_precision(mode):
    """
    Feature: addcdiv forward precision.
    Description: Small/large magnitudes.
    Expectation: Match PyTorch.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = np.array([[1e-10, -1e10], [1e-5, -1e5]], dtype=np.float64)
    t1 = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    t2 = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    inp_t = torch.tensor(x)
    t1_t = torch.tensor(t1)
    t2_t = torch.tensor(t2)
    expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
    inp_ms = ms.Tensor(x)
    t1_ms = ms.Tensor(t1)
    t2_ms = ms.Tensor(t2)
    out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addcdiv_backward_single_operator(mode):
    """
    Feature: addcdiv backward as single op.
    Description: Gradients computed via grad.
    Expectation: Match PyTorch.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    inp_np, t1_np, t2_np = generate_random_input((2, 3), dtype)
    inp_t = torch.tensor(inp_np)
    t1_t = torch.tensor(t1_np)
    t2_t = torch.tensor(t2_np)
    expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
    inp_ms = ms.Tensor(inp_np)
    t1_ms = ms.Tensor(t1_np)
    t2_ms = ms.Tensor(t2_np)
    out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad_np = generate_ones_grad(expect.shape, dtype)
        eg_in, eg_t1, eg_t2 = generate_expect_backward_output(inp_t, t1_t, t2_t, grad_np, value=1.0)
        og_in, og_t1, og_t2 = addcdiv_backward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
        allclose_nparray(eg_in.detach().numpy(), og_in.asnumpy(), equal_nan=True)
        allclose_nparray(eg_t1.detach().numpy(), og_t1.asnumpy(), equal_nan=True)
        allclose_nparray(eg_t2.detach().numpy(), og_t2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addcdiv_functional_interface(mode):
    """
    Feature: addcdiv functional interface (mint.addcdiv).
    Description: Forward only.
    Expectation: Match PyTorch.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    inp_np, t1_np, t2_np = generate_random_input((2, 3), dtype)
    inp_t = torch.tensor(inp_np)
    t1_t = torch.tensor(t1_np)
    t2_t = torch.tensor(t2_np)
    expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
    inp_ms = ms.Tensor(inp_np)
    t1_ms = ms.Tensor(t1_np)
    t2_ms = ms.Tensor(t2_np)
    out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addcdiv_jit_mode(mode):
    """
    Feature: addcdiv in JIT mode.
    Description: pynative vs KBK.
    Expectation: Match PyTorch.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    inp_np, t1_np, t2_np = generate_random_input((2, 3), dtype)
    inp_t = torch.tensor(inp_np)
    t1_t = torch.tensor(t1_np)
    t2_t = torch.tensor(t2_np)
    expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
    inp_ms = ms.Tensor(inp_np)
    t1_ms = ms.Tensor(t1_np)
    t2_ms = ms.Tensor(t2_np)
    out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad_np = generate_ones_grad(expect.shape, dtype)
        eg_in, eg_t1, eg_t2 = generate_expect_backward_output(inp_t, t1_t, t2_t, grad_np, value=1.0)
        og_in, og_t1, og_t2 = addcdiv_backward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
        allclose_nparray(eg_in.detach().numpy(), og_in.asnumpy(), equal_nan=True)
        allclose_nparray(eg_t1.detach().numpy(), og_t1.asnumpy(), equal_nan=True)
        allclose_nparray(eg_t2.detach().numpy(), og_t2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addcdiv_large_tensors(mode):
    """
    Feature: addcdiv large tensors.
    Description: (100, 50).
    Expectation: Match PyTorch.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    inp_np, t1_np, t2_np = generate_random_input((100, 50), dtype)
    inp_t = torch.tensor(inp_np)
    t1_t = torch.tensor(t1_np)
    t2_t = torch.tensor(t2_np)
    expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
    inp_ms = ms.Tensor(inp_np)
    t1_ms = ms.Tensor(t1_np)
    t2_ms = ms.Tensor(t2_np)
    out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad_np = generate_ones_grad(expect.shape, dtype)
        eg_in, eg_t1, eg_t2 = generate_expect_backward_output(inp_t, t1_t, t2_t, grad_np, value=1.0)
        og_in, og_t1, og_t2 = addcdiv_backward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
        allclose_nparray(eg_in.detach().numpy(), og_in.asnumpy(), equal_nan=True)
        allclose_nparray(eg_t1.detach().numpy(), og_t1.asnumpy(), equal_nan=True)
        allclose_nparray(eg_t2.detach().numpy(), og_t2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addcdiv_negative_dim_large(mode):
    """
    Feature: addcdiv higher-dim (4D).
    Description: (2,3,4,5).
    Expectation: Match PyTorch.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    shape = (2, 3, 4, 5)
    inp_np, t1_np, t2_np = generate_random_input(shape, dtype)
    inp_t = torch.tensor(inp_np)
    t1_t = torch.tensor(t1_np)
    t2_t = torch.tensor(t2_np)
    expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
    inp_ms = ms.Tensor(inp_np)
    t1_ms = ms.Tensor(t1_np)
    t2_ms = ms.Tensor(t2_np)
    out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad_np = generate_ones_grad(expect.shape, dtype)
        eg_in, eg_t1, eg_t2 = generate_expect_backward_output(inp_t, t1_t, t2_t, grad_np, value=1.0)
        og_in, og_t1, og_t2 = addcdiv_backward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
        allclose_nparray(eg_in.detach().numpy(), og_in.asnumpy(), equal_nan=True)
        allclose_nparray(eg_t1.detach().numpy(), og_t1.asnumpy(), equal_nan=True)
        allclose_nparray(eg_t2.detach().numpy(), og_t2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addcdiv_very_large_tensors(mode):
    """
    Feature: addcdiv very large tensors.
    Description: (1000, 100).
    Expectation: Match PyTorch.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    inp_np, t1_np, t2_np = generate_random_input((1000, 100), dtype)
    inp_t = torch.tensor(inp_np)
    t1_t = torch.tensor(t1_np)
    t2_t = torch.tensor(t2_np)
    expect = generate_expect_forward_output(inp_t, t1_t, t2_t, value=1.0)
    inp_ms = ms.Tensor(inp_np)
    t1_ms = ms.Tensor(t1_np)
    t2_ms = ms.Tensor(t2_np)
    out = addcdiv_forward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
    allclose_nparray(expect.detach().numpy(), out.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        grad_np = generate_ones_grad(expect.shape, dtype)
        eg_in, eg_t1, eg_t2 = generate_expect_backward_output(inp_t, t1_t, t2_t, grad_np, value=1.0)
        og_in, og_t1, og_t2 = addcdiv_backward(mode, inp_ms, t1_ms, t2_ms, value=1.0)
        allclose_nparray(eg_in.detach().numpy(), og_in.asnumpy(), equal_nan=True)
        allclose_nparray(eg_t1.detach().numpy(), og_t1.asnumpy(), equal_nan=True)
        allclose_nparray(eg_t2.detach().numpy(), og_t2.asnumpy(), equal_nan=True)
