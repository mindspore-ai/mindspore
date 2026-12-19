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
"""exp_ op test case"""
# pylint: disable=unused-variable,import-error,too-many-locals
import pytest
import numpy as np
import mindspore as ms
from mindspore import context, ops, jit, mint
from mindspore.nn import Cell
import torch
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def _set_mode(mode):
    """Set execution mode."""
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_random_input(shape, dtype, low=-1.0, high=1.0):
    """Generate random input."""
    return np.random.uniform(low, high, size=shape).astype(dtype)


def generate_special_input(shape, special_type):
    """Generate input with inf or nan."""
    x = np.ones(shape, dtype=np.float32)
    if special_type == "inf":
        x.flat[0] = np.inf
        if x.size > 1:
            x.flat[-1] = -np.inf
    else:
        x.flat[0] = np.nan
    return x


def generate_ones_grad(shape, dtype):
    """Generate gradient tensor with ones."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x):
    """Generate expected forward output with PyTorch."""
    x = x * 1
    x.exp_()
    return x


def generate_expect_backward_output(x, grad):
    """Generate expected backward output with PyTorch."""
    x.requires_grad = True
    out = (x * 1).exp_()
    out.backward(grad)
    return x.grad


def exp__forward_func(x):
    """MindSpore forward function for exp_."""
    x = x * 1
    return x.exp_()


def exp__backward_func(x):
    """MindSpore backward function for exp_."""
    return ops.grad(exp__forward_func, (0,))(x)


KBK_EXP_FORWARD = jit(exp__forward_func, backend="ms_backend", jit_level="O0")
KBK_EXP_BACKWARD = jit(exp__backward_func, backend="ms_backend", jit_level="O0")


def run_exp_forward(mode, x):
    """Run exp_ forward in pynative or KBK mode."""
    if mode == "pynative":
        return exp__forward_func(x)
    return KBK_EXP_FORWARD(x)


def run_exp_backward(mode, x):
    """Run exp_ backward in pynative or KBK mode."""
    if mode == "pynative":
        return exp__backward_func(x)
    return KBK_EXP_BACKWARD(x)


class ExpInplaceNet(Cell):  # pylint: disable=too-few-public-methods
    """Dynamic shape net for exp_."""

    def construct(self, x):
        """Forward pass for exp_ with dynamic shape."""
        x = x * 1
        return x.exp_()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_exp__std(mode):
    """
    Feature: standard forward/backward for exp_.
    Description: test exp_ with regular float32 input.
    Expectation: forward result and gradient match PyTorch.
    """
    _set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)

    expect = generate_expect_forward_output(torch.tensor(x))
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.tensor(x), torch.tensor(grad))

    output = run_exp_forward(mode, ms.Tensor(x))
    output_grad = run_exp_backward(mode, ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_exp__dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for exp_.
    Description: test exp_ on float16/float32/float64.
    Expectation: forward result and gradient match PyTorch.
    """
    _set_mode(mode)
    x = generate_random_input((3, 4), dtype)

    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map[dtype])
    expect = generate_expect_forward_output(torch_x)
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad, dtype=torch_dtype_map[dtype]))

    output = run_exp_forward(mode, ms.Tensor(x))
    output_grad = run_exp_backward(mode, ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [
    (),
    (1,),
    (2, 3),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 2, 2, 3, 4),
    (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4),
    (2, 1, 2, 1, 2, 2, 3, 4),
])
def test_exp__dimensions(mode, shape):
    """
    Feature: dimension coverage for exp_.
    Description: test exp_ with 0D to 8D inputs.
    Expectation: forward result and gradient match PyTorch.
    """
    _set_mode(mode)
    x = generate_random_input(shape, np.float32)

    expect = generate_expect_forward_output(torch.tensor(x))
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.tensor(x), torch.tensor(grad))

    output = run_exp_forward(mode, ms.Tensor(x))
    output_grad = run_exp_backward(mode, ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_exp__empty_tensor(mode):
    """
    Feature: empty tensor support for exp_.
    Description: test exp_ on empty tensors.
    Expectation: shape/value/gradient match PyTorch.
    """
    _set_mode(mode)
    for shape in [(0,), (2, 0), (0, 3, 4)]:
        x = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.tensor(x))
        grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
        expect_grad = generate_expect_backward_output(torch.tensor(x), torch.tensor(grad))

        output = run_exp_forward(mode, ms.Tensor(x))
        output_grad = run_exp_backward(mode, ms.Tensor(x))

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["inf", "nan"])
def test_exp__inf_nan(mode, special_type):
    """
    Feature: special value support for exp_.
    Description: test exp_ with inf/nan input.
    Expectation: forward result and gradient match PyTorch.
    """
    _set_mode(mode)
    x = generate_special_input((2, 3, 4), special_type)

    expect = generate_expect_forward_output(torch.tensor(x))
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch.tensor(x), torch.tensor(grad))

    output = run_exp_forward(mode, ms.Tensor(x))
    output_grad = run_exp_backward(mode, ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("value_range", [(-1, 1), (-20, 20), (-80, -1), (1, 80)])
def test_exp__input_value_range(mode, value_range):
    """
    Feature: input value range coverage for exp_.
    Description: test exp_ on different numeric ranges.
    Expectation: forward result and gradient match PyTorch.
    """
    _set_mode(mode)
    low, high = value_range
    x = generate_random_input((2, 3, 4), np.float32, low=low, high=high)

    expect = generate_expect_forward_output(torch.tensor(x))
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.tensor(x), torch.tensor(grad))

    output = run_exp_forward(mode, ms.Tensor(x))
    output_grad = run_exp_backward(mode, ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_exp__implicit_conversion(mode):
    """
    Feature: implicit type conversion for exp_.
    Description: exp_ requires float input; verify tensor from numpy propagates dtype correctly.
    Expectation: ms.Tensor(numpy_array) works and matches PyTorch for float types.
    """
    _set_mode(mode)
    x = np.array([[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]], dtype=np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))

    ms_x = ms.Tensor(x)
    output = run_exp_forward(mode, ms_x)
    output_grad = run_exp_backward(mode, ms_x)

    assert output.asnumpy().dtype == np.float32
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_exp__bf16(mode):
    """
    Feature: bf16 support for exp_.
    Description: test exp_ with bfloat16 inputs.
    Expectation: forward and backward match PyTorch within bf16 tolerance.
    """
    _set_mode(mode)
    x = generate_random_input((3, 4), np.float32)
    ms_x = ms.Tensor(x, dtype=ms.bfloat16)
    pt_x = torch.tensor(x, dtype=torch.bfloat16)

    expect = generate_expect_forward_output(pt_x).to(torch.float32)
    output = run_exp_forward(mode, ms_x).astype(ms.float32)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(pt_x, torch.tensor(grad, dtype=torch.bfloat16)).to(torch.float32)
    output_grad = run_exp_backward(mode, ms_x).astype(ms.float32)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_exp__non_contiguous(mode):
    """
    Feature: non-contiguous input support for exp_.
    Description: test exp_ on transposed view tensor.
    Expectation: forward result and gradient match PyTorch.
    """
    _set_mode(mode)
    x = generate_random_input((3, 4, 5), np.float32)

    pt_x_base = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    pt_out = (pt_x * 1).exp_()
    pt_out.sum().backward()
    expect = pt_out.detach().numpy()
    expect_grad = pt_x_base.grad.transpose(0, 1).numpy()

    ms_x = mint.transpose(ms.Tensor(x), 0, 1)
    assert not ms_x.is_contiguous()
    output = run_exp_forward(mode, ms_x)
    output_grad = run_exp_backward(mode, ms_x)

    allclose_nparray(expect, output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("has_dynamic_rank", [False, True])
def test_exp__dynamic_shape(mode, has_dynamic_rank):
    """
    Feature: dynamic shape/rank support for exp_.
    Description: test exp_ with dynamic shape and optional dynamic rank.
    Expectation: forward result and gradient match PyTorch for each shape.
    """
    _set_mode(mode)

    if mode == "pynative":
        for shape in [(2, 3), (5, 3)]:
            x = generate_random_input(shape, np.float32)
            output = run_exp_forward(mode, ms.Tensor(x))
            output_grad = run_exp_backward(mode, ms.Tensor(x))
            torch_x = torch.tensor(x, requires_grad=True)
            torch_out = torch.exp(torch_x)
            torch_out.sum().backward()
            expect = torch_out.detach().numpy()
            expect_grad = torch_x.grad.numpy()
            allclose_nparray(expect, output.asnumpy(), rtol=0, atol=0, equal_nan=True)
            allclose_nparray(expect_grad, output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
        return

    net = ExpInplaceNet()
    if has_dynamic_rank:
        x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    else:
        x_dyn = ms.Tensor(shape=[None, 3], dtype=ms.float32)
    net.set_inputs(x_dyn)

    def exp_net_sum(x_in):
        return net(x_in).sum()

    grad_fn = ops.grad(exp_net_sum, (0,))

    test_shapes = [(2, 3), (5, 3)] if not has_dynamic_rank else [(2, 3), (2, 3, 4)]
    for shape in test_shapes:
        x = generate_random_input(shape, np.float32)
        output = net(ms.Tensor(x))
        output_grad = grad_fn(ms.Tensor(x))
        torch_x = torch.tensor(x, requires_grad=True)
        torch_out = torch.exp(torch_x)
        torch_out.sum().backward()
        expect = torch_out.detach().numpy()
        expect_grad = torch_x.grad.numpy()
        assert output.shape == shape
        allclose_nparray(expect, output.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(expect_grad, output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
