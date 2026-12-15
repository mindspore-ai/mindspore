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
"""add_ op test case"""
# pylint: disable=unused-variable,import-error,too-many-locals
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, jit, mint, vmap
from mindspore.nn import Cell
import torch
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def _set_mode(mode):
    """Set MindSpore execution mode."""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_random_input(shape, dtype, low=-1.0, high=1.0):
    """Generate random input data."""
    return np.random.uniform(low, high, shape).astype(dtype)


def generate_special_input(shape, special_type):
    """Generate special value input."""
    x = np.ones(shape, dtype=np.float32)
    if special_type == "inf":
        x.flat[0] = np.inf
        if x.size > 1:
            x.flat[-1] = -np.inf
    else:
        x.flat[0] = np.nan
    return x


def generate_ones_grad(shape, dtype):
    """Generate gradient of ones."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, other, alpha=1.0):
    """Generate expected forward output using PyTorch."""
    x = x * 1
    x.add_(other, alpha=alpha)
    return x


def generate_expect_backward_output(x, other, grad, alpha=1.0):
    """Generate expected backward output using PyTorch."""
    x.requires_grad = True
    x_new = x * 1
    out = x_new.add_(other, alpha=alpha)
    out.backward(grad)
    return x.grad


def add__forward_func(x, other, alpha=1.0):
    """MindSpore forward function for add_."""
    x = x * 1
    return x.add_(other, alpha=alpha)


def add__backward_func(x, other, alpha=1.0):
    """MindSpore backward function for add_."""
    return ops.grad(add__forward_func, (0,))(x, other, alpha)


KBK_ADD_FORWARD = jit(add__forward_func, backend="ms_backend", jit_level="O0")
KBK_ADD_BACKWARD = jit(add__backward_func, backend="ms_backend", jit_level="O0")


def run_add_forward(mode, x, other, alpha=1.0):
    """Run add_ forward in pynative or KBK mode."""
    if mode == "pynative":
        return add__forward_func(x, other, alpha)
    return KBK_ADD_FORWARD(x, other, alpha)


def run_add_backward(mode, x, other, alpha=1.0):
    """Run add_ backward in pynative or KBK mode."""
    if mode == "pynative":
        return add__backward_func(x, other, alpha)
    return KBK_ADD_BACKWARD(x, other, alpha)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_add__std(mode):
    """
    Feature: standard forward/backward for add_ with tensor input.
    Description: test add_ with tensor other and alpha.
    Expectation: results match PyTorch.
    """
    _set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_random_input((2, 3, 4), np.float32)
    alpha = 1.5

    expect = generate_expect_forward_output(torch.tensor(x), torch.tensor(other), alpha)
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.tensor(x), torch.tensor(other), torch.tensor(grad), alpha)

    output = run_add_forward(mode, ms.Tensor(x), ms.Tensor(other), alpha)
    output_grad = run_add_backward(mode, ms.Tensor(x), ms.Tensor(other), alpha)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_adds__std(mode):
    """
    Feature: standard forward/backward for add_ with scalar input.
    Description: test add_ with scalar other and alpha.
    Expectation: results match PyTorch.
    """
    _set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    other = 2.0
    alpha = 0.75

    expect = generate_expect_forward_output(torch.tensor(x), other, alpha)
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.tensor(x), other, torch.tensor(grad), alpha)

    output = run_add_forward(mode, ms.Tensor(x), other, alpha)
    output_grad = run_add_backward(mode, ms.Tensor(x), other, alpha)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_add__dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for add_ with tensor input.
    Description: verify forward/backward across float16/32/64.
    Expectation: results match PyTorch within dtype tolerance.
    """
    _set_mode(mode)
    x = generate_random_input((3, 4), dtype)
    other = generate_random_input((3, 4), dtype)
    alpha = 1.25

    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map[dtype])
    torch_other = torch.tensor(other, dtype=torch_dtype_map[dtype])
    expect = generate_expect_forward_output(torch_x, torch_other, alpha)
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, torch_other, torch.tensor(grad), alpha)

    output = run_add_forward(mode, ms.Tensor(x), ms.Tensor(other), alpha)
    output_grad = run_add_backward(mode, ms.Tensor(x), ms.Tensor(other), alpha)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_adds__dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for add_ with scalar input.
    Description: verify forward/backward for scalar other across float16/32/64.
    Expectation: results match PyTorch within dtype tolerance.
    """
    _set_mode(mode)
    x = generate_random_input((3, 4), dtype)
    other = 2.0
    alpha = 0.5

    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map[dtype])
    expect = generate_expect_forward_output(torch_x, other, alpha)
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, other, torch.tensor(grad), alpha)

    output = run_add_forward(mode, ms.Tensor(x), other, alpha)
    output_grad = run_add_backward(mode, ms.Tensor(x), other, alpha)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_add__empty_tensor(mode):
    """
    Feature: empty tensor support for add_.
    Description: test add_ on empty tensors.
    Expectation: shape/value/grad match PyTorch.
    """
    _set_mode(mode)
    alpha = 1.0
    for shape in [(0,), (2, 0), (0, 3, 4)]:
        x = generate_random_input(shape, np.float32)
        other = generate_random_input(shape, np.float32)

        expect = generate_expect_forward_output(torch.tensor(x), torch.tensor(other), alpha)
        grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
        expect_grad = generate_expect_backward_output(torch.tensor(x), torch.tensor(other), torch.tensor(grad), alpha)

        output = run_add_forward(mode, ms.Tensor(x), ms.Tensor(other), alpha)
        output_grad = run_add_backward(mode, ms.Tensor(x), ms.Tensor(other), alpha)

        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["inf", "nan"])
def test_add__inf_nan(mode, special_type):
    """
    Feature: special value support for add_.
    Description: test add_ with inf/nan in input tensors.
    Expectation: forward/backward match PyTorch.
    """
    _set_mode(mode)
    alpha = 1.0
    x = generate_special_input((2, 3, 4), special_type)
    other = generate_random_input((2, 3, 4), np.float32)

    expect = generate_expect_forward_output(torch.tensor(x), torch.tensor(other), alpha)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch.tensor(x), torch.tensor(other), torch.tensor(grad), alpha)

    output = run_add_forward(mode, ms.Tensor(x), ms.Tensor(other), alpha)
    output_grad = run_add_backward(mode, ms.Tensor(x), ms.Tensor(other), alpha)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_add__non_contiguous(mode):
    """
    Feature: non-contiguous input support for add_.
    Description: test add_ on transposed views.
    Expectation: forward/backward match PyTorch.
    """
    _set_mode(mode)
    alpha = 1.0
    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_random_input((2, 3, 4), np.float32)

    pt_x = torch.tensor(x).transpose(0, 1)
    pt_other = torch.tensor(other).transpose(0, 1)
    assert not pt_x.is_contiguous()
    assert not pt_other.is_contiguous()

    expect = generate_expect_forward_output(pt_x, pt_other, alpha)
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output(pt_x, pt_other, torch.tensor(grad), alpha)

    ms_x = mint.transpose(ms.Tensor(x), 0, 1)
    ms_other = mint.transpose(ms.Tensor(other), 0, 1)
    assert not ms_x.is_contiguous()
    assert not ms_other.is_contiguous()

    output = run_add_forward(mode, ms_x, ms_other, alpha)
    output_grad = run_add_backward(mode, ms_x, ms_other, alpha)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("batch", [8, 16, 32, 64, 128])
def test_add__vmap(batch):
    """
    Feature: vmap support for add_.
    Description: vectorize add_ across batch dimension.
    Expectation: results are consistent with numpy formula.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    alpha = 1.25
    x = generate_random_input((batch, 3), np.float32)
    other = generate_random_input((batch, 3), np.float32)
    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)

    def add_inplace_func(a, b):
        """Inplace add helper for vmap."""
        a = a * 1
        return a.add_(b, alpha=alpha)

    output = vmap(add_inplace_func)(ms_x, ms_other)
    expect = x + alpha * other
    allclose_nparray(expect, output.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
def test_add__dynamic_shape():
    """
    Feature: dynamic shape support for add_.
    Description: run add_ with dynamic first dimension in graph mode.
    Expectation: output shape/value are correct across different input shapes.
    """
    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    alpha = 2.0

    class AddInplaceNet(Cell):
        # pylint: disable=too-few-public-methods
        """Dynamic shape net for add_."""
        def __init__(self, alpha_value):
            super().__init__()
            self.alpha = alpha_value

        def construct(self, x, y):
            """Add in-place on a copied tensor."""
            x = x * 1
            return x.add_(y, alpha=self.alpha)

    net = AddInplaceNet(alpha)
    x_dyn = ms.Tensor(shape=[None, 3], dtype=ms.float32)
    y_dyn = ms.Tensor(shape=[None, 3], dtype=ms.float32)
    net.set_inputs(x_dyn, y_dyn)

    x1 = generate_random_input((2, 3), np.float32)
    y1 = generate_random_input((2, 3), np.float32)
    out1 = net(ms.Tensor(x1), ms.Tensor(y1))
    assert out1.shape == (2, 3)
    allclose_nparray(x1 + alpha * y1, out1.asnumpy(), rtol=0, atol=0, equal_nan=True)

    x2 = generate_random_input((5, 3), np.float32)
    y2 = generate_random_input((5, 3), np.float32)
    out2 = net(ms.Tensor(x2), ms.Tensor(y2))
    assert out2.shape == (5, 3)
    allclose_nparray(x2 + alpha * y2, out2.asnumpy(), rtol=0, atol=0, equal_nan=True)
