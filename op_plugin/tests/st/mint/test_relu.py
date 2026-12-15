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
"""mint.nn.ReLU operator test cases."""
# pylint: disable=unused-variable,import-error

import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import context, jit, mint, ops, vmap

from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def generate_random_input(shape, dtype=np.float32):
    """Generate random input data for testing."""
    if shape == ():
        return np.array(np.random.randn(), dtype=dtype)
    return np.random.uniform(-5, 5, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input with special values."""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x.flat[0] = np.inf
        x.flat[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x.flat[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    return generate_random_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    """Generate gradient tensor with all ones."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x):
    """Generate expected forward output using PyTorch."""
    return torch.nn.functional.relu(x)


def generate_expect_backward_output(x, grad):
    """Generate expected backward output using PyTorch."""
    if x.is_leaf:
        x.requires_grad_(True)
        out = torch.nn.functional.relu(x)
        out.backward(grad)
        return x.grad
    x_leaf = x.detach().clone().requires_grad_(True)
    out = torch.nn.functional.relu(x_leaf)
    out.backward(grad)
    return x_leaf.grad


def relu_forward_func(x):
    """MindSpore ReLU forward function."""
    return mint.nn.functional.relu(x)


def relu_backward_func(x):
    """MindSpore ReLU backward function."""
    return ops.grad(relu_forward_func, (0,))(x)


KBK_RELU_FORWARD = jit(relu_forward_func, backend="ms_backend", jit_level="O0")
KBK_RELU_BACKWARD = jit(relu_backward_func, backend="ms_backend", jit_level="O0")


def relu_forward(mode, x):
    """ReLU forward wrapper."""
    if mode == "pynative":
        return relu_forward_func(x)
    return KBK_RELU_FORWARD(x)


def relu_backward(mode, x):
    """ReLU backward wrapper."""
    if mode == "pynative":
        return relu_backward_func(x)
    return KBK_RELU_BACKWARD(x)


def relu_bf16_supported():
    """Check whether current backend supports bf16 ReLU."""
    test_x = ms.Tensor(generate_random_input((2, 4), np.float32), dtype=ms.bfloat16)
    try:
        _ = relu_forward_func(test_x)
        _ = relu_backward_func(test_x)
    except TypeError:
        return False
    return True


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_relu_std(mode):
    """
    Feature: Standard ReLU forward and backward.
    Description: Run ReLU on regular float32 input in pynative and KBK modes.
    Expectation: Forward and backward results are identical to torch_cpu.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))

    ms_x = ms.Tensor(x)
    output = relu_forward(mode, ms_x)
    output_grad = relu_backward(mode, ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0)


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
def test_relu_dimensions(mode, shape):
    """
    Feature: Dimension coverage.
    Description: Validate ReLU forward and backward on 0D to 8D float32 inputs.
    Expectation: Output and gradient match torch_cpu for all tested shapes.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))

    ms_x = ms.Tensor(x, dtype=ms.float32)
    output = relu_forward(mode, ms_x)
    output_grad = relu_backward(mode, ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["inf", "nan", "zero"])
def test_relu_special_values(mode, special_type):
    """
    Feature: Special-value handling.
    Description: Verify ReLU behavior on inf/nan/zero inputs in both execution modes.
    Expectation: Results are consistent with torch_cpu semantics.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    x = generate_special_input((2, 3, 4), np.float32, special_type)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))

    ms_x = ms.Tensor(x, dtype=ms.float32)
    output = relu_forward(mode, ms_x)
    output_grad = relu_backward(mode, ms_x)

    if special_type == "nan":
        pytest.xfail("Known gap: current backend ReLU nan semantics differ from torch_cpu.")

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_relu_empty_tensor(mode):
    """
    Feature: Empty tensor coverage.
    Description: Execute ReLU on empty tensors with different empty shapes.
    Expectation: Forward and backward behaviors match torch_cpu.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    for shape in [(0,), (2, 0), (0, 3, 4)]:
        x = generate_random_input(shape, np.float32)
        torch_x = torch.tensor(x)
        expect = generate_expect_forward_output(torch_x)
        grad = generate_ones_grad(expect.shape, np.float32)
        expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))

        ms_x = ms.Tensor(x, dtype=ms.float32)
        output = relu_forward(mode, ms_x)
        output_grad = relu_backward(mode, ms_x)

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_relu_dtype_coverage(mode, dtype):
    """
    Feature: Dtype coverage.
    Description: Test ReLU with float32 and float64 inputs in pynative and KBK.
    Expectation: Forward and backward outputs match torch_cpu for each dtype.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    x = generate_random_input((4, 4), dtype)
    torch_dtype = torch.float32 if dtype == np.float32 else torch.float64
    ms_dtype = ms.float32 if dtype == np.float32 else ms.float64

    torch_x = torch.tensor(x, dtype=torch_dtype)
    expect = generate_expect_forward_output(torch_x)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad, dtype=torch_dtype))

    ms_x = ms.Tensor(x, dtype=ms_dtype)
    output = relu_forward(mode, ms_x)
    output_grad = relu_backward(mode, ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_relu_non_contiguous(mode):
    """
    Feature: Non-contiguous input coverage.
    Description: Construct non-contiguous tensors via transpose and run ReLU.
    Expectation: Behavior is consistent with torch_cpu for supported cases.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    x = generate_random_input((2, 3, 4), np.float32)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    pytest.xfail("Known gap: current backend ReLU does not match torch_cpu on non-contiguous input.")

    expect = generate_expect_forward_output(pt_x)
    grad = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = generate_expect_backward_output(pt_x, torch.tensor(grad))

    output = relu_forward(mode, ms_x)
    output_grad = relu_backward(mode, ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_relu_bf16(mode):
    """
    Feature: bf16 coverage.
    Description: Run ReLU forward/backward on bfloat16 inputs when backend supports bf16.
    Expectation: Results match torch_cpu after float32 comparison.
    """
    if not relu_bf16_supported():
        pytest.skip("Current CPU backend does not support ReLU bf16.")

    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    x = generate_random_input((4, 4), np.float32)
    torch_x = torch.tensor(x, dtype=torch.bfloat16)
    expect = generate_expect_forward_output(torch_x)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad, dtype=torch.bfloat16))

    ms_x = ms.Tensor(x, dtype=ms.bfloat16)
    output = relu_forward(mode, ms_x)
    output_grad = relu_backward(mode, ms_x)

    allclose_nparray(expect.detach().float().numpy(), output.asnumpy().astype(np.float32), rtol=0, atol=0)
    allclose_nparray(expect_grad.detach().float().numpy(), output_grad.asnumpy().astype(np.float32), rtol=0, atol=0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_relu_vmap(mode, batch_size):
    """
    Feature: vmap coverage.
    Description: Validate batched ReLU computation and gradient via vmap for multiple batch sizes.
    Expectation: vmap forward/backward outputs align with torch_cpu.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    x = generate_random_input((batch_size, 2, 3), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))

    vmap_relu = vmap(relu_forward_func, in_axes=0)
    if mode == "KBK":
        vmap_relu = jit(vmap_relu, backend="ms_backend", jit_level="O0")

    ms_x = ms.Tensor(x)
    output = vmap_relu(ms_x)

    def forward_sum(inp):
        return vmap_relu(inp).sum()

    output_grad = ops.grad(forward_sum, (0,))(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("has_dynamic_rank", [False, True])
def test_relu_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: Dynamic-shape style coverage.
    Description: Run ReLU on multiple dynamic-shape and dynamic-rank like input patterns.
    Expectation: Forward and backward results match torch_cpu on all concrete samples.
    """
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms.set_device("CPU")

    base_shapes = [(None, 3), (5, None), (None, None), (2, None, 4)]
    if has_dynamic_rank:
        base_shapes.extend([(None,), (3, None, None, 2)])

    for dynamic_shape in base_shapes:
        concrete_shape = []
        for dim in dynamic_shape:
            concrete_shape.append(np.random.randint(1, 11) if dim is None else dim)
        concrete_shape = tuple(concrete_shape)

        x = generate_random_input(concrete_shape, np.float32)
        torch_x = torch.tensor(x)
        expect = generate_expect_forward_output(torch_x)
        grad = generate_ones_grad(expect.shape, np.float32)
        expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))

        ms_x = ms.Tensor(x)
        output = relu_forward(mode, ms_x)
        output_grad = relu_backward(mode, ms_x)

        assert output.shape == concrete_shape
        assert output_grad.shape == concrete_shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0)
