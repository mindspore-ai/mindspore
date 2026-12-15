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
"""clamp_ op test case"""
# pylint: disable=unused-variable,import-error,too-many-locals
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, jit, mint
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


def generate_random_input(shape, dtype, low=-2.0, high=2.0):
    """Generate random input data."""
    return np.random.uniform(low, high, shape).astype(dtype)


def generate_special_input(shape, special_type):
    """Generate special value input."""
    if special_type == "inf":
        x = np.ones(shape, dtype=np.float32)
        x.flat[0] = np.inf
        if x.size > 1:
            x.flat[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=np.float32)
        x.flat[0] = np.nan
        return x
    special_gens = {
        "zero": lambda: np.zeros(shape, dtype=np.float32),
        "large": lambda: np.random.uniform(1e6, 1e9, shape).astype(np.float32),
        "small": lambda: np.random.uniform(-1e-9, 1e-9, shape).astype(np.float32),
        "half": lambda: np.full(shape, 0.5, dtype=np.float32),
    }
    if special_type in special_gens:
        return special_gens[special_type]()
    return generate_random_input(shape, np.float32)


def generate_ones_grad(shape, dtype):
    """Generate gradient of ones."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output_scalar(x, min_val=None, max_val=None):
    """Generate expected scalar clamp_ output using PyTorch."""
    x = x * 1
    x.clamp_(min=min_val, max=max_val)
    return x


def generate_expect_backward_output_scalar(x, grad, min_val=None, max_val=None):
    """Generate expected scalar clamp_ gradient using PyTorch."""
    x.requires_grad = True
    x_new = x * 1
    out = x_new.clamp_(min=min_val, max=max_val)
    out.backward(grad)
    return x.grad


def generate_expect_forward_output_tensor(x, min_val=None, max_val=None):
    """Generate expected tensor clamp_ output using PyTorch."""
    x = x * 1
    x.clamp_(min=min_val, max=max_val)
    return x


def generate_expect_backward_output_tensor(x, grad, min_val=None, max_val=None):
    """Generate expected tensor clamp_ gradient using PyTorch."""
    x.requires_grad = True
    x_new = x * 1
    out = x_new.clamp_(min=min_val, max=max_val)
    out.backward(grad)
    return x.grad


def clamp__forward_scalar(x, min_val=None, max_val=None):
    """MindSpore forward function for scalar clamp_."""
    x = x * 1
    return x.clamp_(min=min_val, max=max_val)


def clamp__backward_scalar(x, min_val=None, max_val=None):
    """MindSpore backward function for scalar clamp_."""
    return ops.grad(clamp__forward_scalar, (0,))(x, min_val, max_val)


def clamp__forward_tensor(x, min_val=None, max_val=None):
    """MindSpore forward function for tensor clamp_."""
    x = x * 1
    return x.clamp_(min=min_val, max=max_val)


def clamp__backward_tensor(x, min_val=None, max_val=None):
    """MindSpore backward function for tensor clamp_."""
    return ops.grad(clamp__forward_tensor, (0,))(x, min_val, max_val)


KBK_CLAMP_SCALAR_FORWARD = jit(clamp__forward_scalar, backend="ms_backend", jit_level="O0")
KBK_CLAMP_SCALAR_BACKWARD = jit(clamp__backward_scalar, backend="ms_backend", jit_level="O0")
KBK_CLAMP_TENSOR_FORWARD = jit(clamp__forward_tensor, backend="ms_backend", jit_level="O0")
KBK_CLAMP_TENSOR_BACKWARD = jit(clamp__backward_tensor, backend="ms_backend", jit_level="O0")


def run_clamp_scalar_forward(mode, x, min_val=None, max_val=None):
    """Run scalar clamp_ forward in pynative or KBK mode."""
    if mode == "pynative":
        return clamp__forward_scalar(x, min_val, max_val)
    return KBK_CLAMP_SCALAR_FORWARD(x, min_val, max_val)


def run_clamp_scalar_backward(mode, x, min_val=None, max_val=None):
    """Run scalar clamp_ backward in pynative or KBK mode."""
    if mode == "pynative":
        return clamp__backward_scalar(x, min_val, max_val)
    return KBK_CLAMP_SCALAR_BACKWARD(x, min_val, max_val)


def run_clamp_tensor_forward(mode, x, min_val=None, max_val=None):
    """Run tensor clamp_ forward in pynative or KBK mode."""
    if mode == "pynative":
        return clamp__forward_tensor(x, min_val, max_val)
    return KBK_CLAMP_TENSOR_FORWARD(x, min_val, max_val)


def run_clamp_tensor_backward(mode, x, min_val=None, max_val=None):
    """Run tensor clamp_ backward in pynative or KBK mode."""
    if mode == "pynative":
        return clamp__backward_tensor(x, min_val, max_val)
    return KBK_CLAMP_TENSOR_BACKWARD(x, min_val, max_val)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_clamp__std(mode):
    """
    Feature: standard forward/backward for scalar clamp_.
    Description: test clamp_ with scalar min/max values.
    Expectation: forward and backward results match PyTorch.
    """
    _set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    min_val = -0.5
    max_val = 0.75

    expect = generate_expect_forward_output_scalar(torch.tensor(x), min_val, max_val)
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output_scalar(torch.tensor(x), torch.tensor(grad), min_val, max_val)

    output = run_clamp_scalar_forward(mode, ms.Tensor(x), min_val, max_val)
    output_grad = run_clamp_scalar_backward(mode, ms.Tensor(x), min_val, max_val)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("bounds", [("min_only", -0.5, None), ("max_only", None, 0.75)])
def test_clamp__optional_bounds(mode, bounds):
    """
    Feature: optional scalar bounds support for clamp_.
    Description: test clamp_ with min-only and max-only paths.
    Expectation: forward and backward results match PyTorch.
    """
    _set_mode(mode)
    _, min_val, max_val = bounds
    x = generate_random_input((2, 3, 4), np.float32)

    expect = generate_expect_forward_output_scalar(torch.tensor(x), min_val, max_val)
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output_scalar(torch.tensor(x), torch.tensor(grad), min_val, max_val)

    output = run_clamp_scalar_forward(mode, ms.Tensor(x), min_val, max_val)
    output_grad = run_clamp_scalar_backward(mode, ms.Tensor(x), min_val, max_val)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_clamp__tensor_std(mode):
    """
    Feature: standard forward/backward for tensor clamp_.
    Description: test clamp_ with tensor min/max values.
    Expectation: forward and backward results match PyTorch.
    """
    _set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    min_val = generate_random_input((2, 3, 4), np.float32, low=-1.0, high=0.0)
    max_val = generate_random_input((2, 3, 4), np.float32, low=0.0, high=1.0)

    expect = generate_expect_forward_output_tensor(torch.tensor(x), torch.tensor(min_val), torch.tensor(max_val))
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output_tensor(
        torch.tensor(x), torch.tensor(grad), torch.tensor(min_val), torch.tensor(max_val)
    )

    output = run_clamp_tensor_forward(mode, ms.Tensor(x), ms.Tensor(min_val), ms.Tensor(max_val))
    output_grad = run_clamp_tensor_backward(mode, ms.Tensor(x), ms.Tensor(min_val), ms.Tensor(max_val))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("bounds", [("min_only", True), ("max_only", False)])
def test_clamp__tensor_optional_bounds(mode, bounds):
    """
    Feature: optional tensor bounds support for clamp_.
    Description: test clamp_ with min-only and max-only tensor paths.
    Expectation: forward and backward results match PyTorch.
    """
    _set_mode(mode)
    _, is_min_only = bounds
    x = generate_random_input((2, 3, 4), np.float32)

    if is_min_only:
        min_val = generate_random_input((2, 3, 4), np.float32, low=-1.0, high=0.0)
        max_val = None
        expect = generate_expect_forward_output_tensor(torch.tensor(x), torch.tensor(min_val), None)
        grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
        expect_grad = generate_expect_backward_output_tensor(
            torch.tensor(x), torch.tensor(grad), torch.tensor(min_val), None
        )
        output = run_clamp_tensor_forward(mode, ms.Tensor(x), ms.Tensor(min_val), None)
        output_grad = run_clamp_tensor_backward(mode, ms.Tensor(x), ms.Tensor(min_val), None)
    else:
        min_val = None
        max_val = generate_random_input((2, 3, 4), np.float32, low=0.0, high=1.0)
        expect = generate_expect_forward_output_tensor(torch.tensor(x), None, torch.tensor(max_val))
        grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
        expect_grad = generate_expect_backward_output_tensor(
            torch.tensor(x), torch.tensor(grad), None, torch.tensor(max_val)
        )
        output = run_clamp_tensor_forward(mode, ms.Tensor(x), None, ms.Tensor(max_val))
        output_grad = run_clamp_tensor_backward(mode, ms.Tensor(x), None, ms.Tensor(max_val))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_clamp__dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for scalar clamp_.
    Description: verify clamp_ forward/backward across float16/32/64.
    Expectation: results match PyTorch within dtype tolerance.
    """
    _set_mode(mode)
    x = generate_random_input((3, 4), dtype)
    min_val = -0.5
    max_val = 0.5
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map[dtype])
    expect = generate_expect_forward_output_scalar(torch_x, min_val, max_val)

    output = run_clamp_scalar_forward(mode, ms.Tensor(x), min_val, max_val)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output_scalar(torch_x, torch.tensor(grad), min_val, max_val)
    output_grad = run_clamp_scalar_backward(mode, ms.Tensor(x), min_val, max_val)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_clamp__tensor_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for tensor clamp_.
    Description: verify tensor clamp_ forward/backward across float16/32/64.
    Expectation: results match PyTorch within dtype tolerance.
    """
    _set_mode(mode)
    x = generate_random_input((2, 3, 4), dtype)
    min_val = generate_random_input((2, 3, 4), dtype, low=-1.0, high=0.0)
    max_val = generate_random_input((2, 3, 4), dtype, low=0.0, high=1.0)
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map[dtype])
    torch_min = torch.tensor(min_val, dtype=torch_dtype_map[dtype])
    torch_max = torch.tensor(max_val, dtype=torch_dtype_map[dtype])
    expect = generate_expect_forward_output_tensor(torch_x, torch_min, torch_max)
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output_tensor(torch_x, torch.tensor(grad), torch_min, torch_max)

    output = run_clamp_tensor_forward(mode, ms.Tensor(x), ms.Tensor(min_val), ms.Tensor(max_val))
    output_grad = run_clamp_tensor_backward(mode, ms.Tensor(x), ms.Tensor(min_val), ms.Tensor(max_val))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [
    (),
    (1,),
    (5,),
    (3, 4),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 2, 2, 3, 4),
    (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4),
    (2, 1, 2, 1, 2, 2, 3, 4)
])
def test_clamp__dimensions(mode, shape):
    """
    Feature: dimension coverage for clamp_.
    Description: test clamp_ with 0D to 8D inputs.
    Expectation: forward and backward results match PyTorch.
    """
    _set_mode(mode)
    x = generate_random_input(shape, np.float32)
    min_val = -1.0
    max_val = 1.0
    expect = generate_expect_forward_output_scalar(torch.tensor(x), min_val, max_val)
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output_scalar(torch.tensor(x), torch.tensor(grad), min_val, max_val)

    output = run_clamp_scalar_forward(mode, ms.Tensor(x), min_val, max_val)
    output_grad = run_clamp_scalar_backward(mode, ms.Tensor(x), min_val, max_val)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_clamp__empty_tensor(mode):
    """
    Feature: empty tensor support for clamp_.
    Description: test clamp_ on empty tensors with scalar bounds.
    Expectation: shape/value/grad match PyTorch.
    """
    _set_mode(mode)
    min_val = -0.5
    max_val = 0.5
    for shape in [(0,), (2, 0), (0, 3, 4)]:
        x = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output_scalar(torch.tensor(x), min_val, max_val)
        grad = generate_ones_grad(expect.shape, np.float32)
        expect_grad = generate_expect_backward_output_scalar(torch.tensor(x), torch.tensor(grad), min_val, max_val)

        output = run_clamp_scalar_forward(mode, ms.Tensor(x), min_val, max_val)
        output_grad = run_clamp_scalar_backward(mode, ms.Tensor(x), min_val, max_val)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("range_case", ["zero", "large", "small", "half"])
def test_clamp__input_range(mode, range_case):
    """
    Feature: input range coverage for clamp_.
    Description: test clamp_ with zero/large/small/half input ranges.
    Expectation: forward and backward results match PyTorch.
    """
    _set_mode(mode)
    x = generate_special_input((2, 3, 4), range_case)
    min_val = -0.5
    max_val = 0.5
    expect = generate_expect_forward_output_scalar(torch.tensor(x), min_val, max_val)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output_scalar(torch.tensor(x), torch.tensor(grad), min_val, max_val)

    output = run_clamp_scalar_forward(mode, ms.Tensor(x), min_val, max_val)
    output_grad = run_clamp_scalar_backward(mode, ms.Tensor(x), min_val, max_val)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["inf", "nan"])
def test_clamp__inf_nan(mode, special_type):
    """
    Feature: special value support for clamp_.
    Description: test clamp_ with inf/nan values in input tensor.
    Expectation: forward and backward results match PyTorch.
    """
    _set_mode(mode)
    min_val = -0.5
    max_val = 0.5
    x = generate_special_input((2, 3, 4), special_type)

    expect = generate_expect_forward_output_scalar(torch.tensor(x), min_val, max_val)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output_scalar(torch.tensor(x), torch.tensor(grad), min_val, max_val)

    output = run_clamp_scalar_forward(mode, ms.Tensor(x), min_val, max_val)
    output_grad = run_clamp_scalar_backward(mode, ms.Tensor(x), min_val, max_val)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_clamp__non_contiguous(mode):
    """
    Feature: non-contiguous input support for clamp_.
    Description: test clamp_ on transposed views.
    Expectation: forward and backward results match PyTorch.
    """
    _set_mode(mode)
    min_val = -0.5
    max_val = 0.5
    x = generate_random_input((2, 3, 4), np.float32)

    pt_x = torch.tensor(x).transpose(0, 1)
    assert not pt_x.is_contiguous()

    expect = generate_expect_forward_output_scalar(pt_x, min_val, max_val)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output_scalar(pt_x, torch.tensor(grad), min_val, max_val)

    ms_x = mint.transpose(ms.Tensor(x), 0, 1)
    assert not ms_x.is_contiguous()

    output = run_clamp_scalar_forward(mode, ms_x, min_val, max_val)
    output_grad = run_clamp_scalar_backward(mode, ms_x, min_val, max_val)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_clamp__broadcast(mode):
    """
    Feature: broadcast support for tensor clamp_.
    Description: test clamp_ with broadcastable min/max tensor shapes.
    Expectation: forward and backward results match PyTorch.
    """
    _set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    min_val = generate_random_input((1, 3, 1), np.float32, low=-1.0, high=-0.2)
    max_val = generate_random_input((2, 1, 4), np.float32, low=0.2, high=1.0)

    expect = generate_expect_forward_output_tensor(torch.tensor(x), torch.tensor(min_val), torch.tensor(max_val))
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output_tensor(
        torch.tensor(x), torch.tensor(grad), torch.tensor(min_val), torch.tensor(max_val)
    )

    output = run_clamp_tensor_forward(mode, ms.Tensor(x), ms.Tensor(min_val), ms.Tensor(max_val))
    output_grad = run_clamp_tensor_backward(mode, ms.Tensor(x), ms.Tensor(min_val), ms.Tensor(max_val))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_clamp__implicit_type_cast(mode):
    """
    Feature: implicit type cast support for scalar clamp_.
    Description: test clamp_ with float input and integer scalar bounds.
    Expectation: forward and backward results match PyTorch.
    """
    _set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    min_val = -1
    max_val = 1
    expect = generate_expect_forward_output_scalar(torch.tensor(x), min_val, max_val)
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output_scalar(torch.tensor(x), torch.tensor(grad), min_val, max_val)

    output = run_clamp_scalar_forward(mode, ms.Tensor(x), min_val, max_val)
    output_grad = run_clamp_scalar_backward(mode, ms.Tensor(x), min_val, max_val)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_clamp__multi_tensor_mixed_dtype(mode):
    """
    Feature: mixed dtype support for multi-tensor clamp_ inputs.
    Description: test clamp_ with input/min/max tensors using different dtypes.
    Expectation: forward and backward results match PyTorch.
    """
    _set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    min_val = generate_random_input((2, 3, 4), np.float16, low=-1.0, high=0.0)
    max_val = generate_random_input((2, 3, 4), np.float64, low=0.0, high=1.0)

    expect = generate_expect_forward_output_tensor(torch.tensor(x), torch.tensor(min_val), torch.tensor(max_val))
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output_tensor(
        torch.tensor(x), torch.tensor(grad), torch.tensor(min_val), torch.tensor(max_val)
    )

    output = run_clamp_tensor_forward(mode, ms.Tensor(x), ms.Tensor(min_val), ms.Tensor(max_val))
    output_grad = run_clamp_tensor_backward(mode, ms.Tensor(x), ms.Tensor(min_val), ms.Tensor(max_val))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_clamp__input_constraints(mode):
    """
    Feature: input constraint coverage for clamp_.
    Description: test clamp_ when min is greater than max.
    Expectation: forward and backward results match PyTorch behavior.
    """
    _set_mode(mode)

    x = generate_random_input((2, 3, 4), np.float32)
    min_val = 1.0
    max_val = -1.0
    expect = generate_expect_forward_output_scalar(torch.tensor(x), min_val, max_val)
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output_scalar(torch.tensor(x), torch.tensor(grad), min_val, max_val)
    output = run_clamp_scalar_forward(mode, ms.Tensor(x), min_val, max_val)
    output_grad = run_clamp_scalar_backward(mode, ms.Tensor(x), min_val, max_val)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)

    min_tensor = np.full((2, 3, 4), 1.0, dtype=np.float32)
    max_tensor = np.full((2, 3, 4), -1.0, dtype=np.float32)
    expect_tensor = generate_expect_forward_output_tensor(
        torch.tensor(x), torch.tensor(min_tensor), torch.tensor(max_tensor)
    )
    grad_tensor = generate_ones_grad(expect_tensor.shape, expect_tensor.detach().numpy().dtype)
    expect_tensor_grad = generate_expect_backward_output_tensor(
        torch.tensor(x), torch.tensor(grad_tensor), torch.tensor(min_tensor), torch.tensor(max_tensor)
    )
    output_tensor = run_clamp_tensor_forward(mode, ms.Tensor(x), ms.Tensor(min_tensor), ms.Tensor(max_tensor))
    output_tensor_grad = run_clamp_tensor_backward(mode, ms.Tensor(x), ms.Tensor(min_tensor), ms.Tensor(max_tensor))
    allclose_nparray(expect_tensor.detach().numpy(), output_tensor.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_tensor_grad.detach().numpy(), output_tensor_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_clamp__dynamic_shape(mode):
    """
    Feature: dynamic shape support for clamp_.
    Description: one graph compiled with dynamic placeholder; run with multiple concrete shapes.
    Expectation: forward and backward results match PyTorch for all concrete shapes.
    """
    _set_mode(mode)
    min_val = -0.5
    max_val = 0.5

    if mode == "pynative":
        def forward_fn(x):
            return clamp__forward_scalar(x, min_val, max_val)
        def backward_fn(x):
            return clamp__backward_scalar(x, min_val, max_val)
    else:
        x_dyn = ms.Tensor(shape=[None, None], dtype=ms.float32)

        def forward_wrapper(x):
            return clamp__forward_scalar(x, min_val, max_val)

        def backward_wrapper(x):
            return clamp__backward_scalar(x, min_val, max_val)

        forward_fn = jit(
            forward_wrapper,
            input_signature=(x_dyn,),
            backend="ms_backend",
            jit_level="O0",
        )
        backward_fn = jit(
            backward_wrapper,
            input_signature=(x_dyn,),
            backend="ms_backend",
            jit_level="O0",
        )

    concrete_shapes = [(2, 3), (5, 4), (1, 10)]
    for shape in concrete_shapes:
        x = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output_scalar(torch.tensor(x), min_val, max_val)
        grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
        expect_grad = generate_expect_backward_output_scalar(
            torch.tensor(x), torch.tensor(grad), min_val, max_val
        )

        ms_x = ms.Tensor(x)
        output = forward_fn(ms_x)
        output_grad = backward_fn(ms_x)

        assert output.shape == shape
        assert output_grad.shape == shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
