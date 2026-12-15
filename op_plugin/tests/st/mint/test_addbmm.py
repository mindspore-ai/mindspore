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
""" addbmm op test case """
# pylint: disable=unused-variable
import numpy as np
import mindspore as ms
from mindspore import mint, vmap, jit, ops
from tests.utils.tools import allclose_nparray, needs_backward
from tests.utils.mark_utils import arg_mark
import torch
import pytest

np.random.seed(42)


def generate_expect_forward_output(input_tensor, batch1, batch2, beta=1, alpha=1):
    """Get PyTorch addbmm forward output."""
    return torch.addbmm(input_tensor, batch1, batch2, beta=beta, alpha=alpha)


def generate_ones_grad(shape, dtype):
    """Generate gradient input with all ones."""
    return np.ones(shape).astype(dtype)


def generate_expect_backward_output(input_tensor, batch1, batch2, grad, beta=1, alpha=1):
    """Generate expected backward propagation results using PyTorch."""
    input_leaf = input_tensor.detach().clone().requires_grad_(True)
    batch1_leaf = batch1.detach().clone().requires_grad_(True)
    batch2_leaf = batch2.detach().clone().requires_grad_(True)
    out = torch.addbmm(input_leaf, batch1_leaf, batch2_leaf, beta=beta, alpha=alpha)
    out.backward(torch.tensor(grad))
    return input_leaf.grad, batch1_leaf.grad, batch2_leaf.grad


def generate_addbmm_special_input(input_shape, batch1_shape, batch2_shape, special_type):
    """Generate input, batch1, batch2 with special values (zero, large, small)."""
    if special_type == "zero":
        input_np = np.zeros(input_shape, dtype=np.float32)
        batch1_np = np.zeros(batch1_shape, dtype=np.float32)
        batch2_np = np.zeros(batch2_shape, dtype=np.float32)
    elif special_type == "large":
        input_np = np.random.uniform(1e6, 1e9, input_shape).astype(np.float32)
        batch1_np = np.random.uniform(1e6, 1e9, batch1_shape).astype(np.float32)
        batch2_np = np.random.uniform(1e6, 1e9, batch2_shape).astype(np.float32)
    elif special_type == "small":
        input_np = np.random.uniform(-1e-9, 1e-9, input_shape).astype(np.float32)
        batch1_np = np.random.uniform(-1e-9, 1e-9, batch1_shape).astype(np.float32)
        batch2_np = np.random.uniform(-1e-9, 1e-9, batch2_shape).astype(np.float32)
    else:
        input_np = np.random.randn(*input_shape).astype(np.float32)
        batch1_np = np.random.randn(*batch1_shape).astype(np.float32)
        batch2_np = np.random.randn(*batch2_shape).astype(np.float32)
    return input_np, batch1_np, batch2_np


def addbmm_forward_func(input_tensor, batch1, batch2, beta=1, alpha=1):
    return mint.addbmm(input_tensor, batch1, batch2, beta=beta, alpha=alpha)


def addbmm_backward_func_input(input_tensor, batch1, batch2, beta=1, alpha=1):
    """MindSpore backward propagation function for input."""
    return ops.grad(addbmm_forward_func, (0,))(input_tensor, batch1, batch2, beta, alpha)


def addbmm_backward_func_batch1(input_tensor, batch1, batch2, beta=1, alpha=1):
    """MindSpore backward propagation function for batch1."""
    return ops.grad(addbmm_forward_func, (1,))(input_tensor, batch1, batch2, beta, alpha)


def addbmm_backward_func_batch2(input_tensor, batch1, batch2, beta=1, alpha=1):
    """MindSpore backward propagation function for batch2."""
    return ops.grad(addbmm_forward_func, (2,))(input_tensor, batch1, batch2, beta, alpha)


KBK_ADDBMM_FORWARD = jit(addbmm_forward_func, backend="ms_backend", jit_level="O0")
KBK_ADDBMM_BACKWARD_INPUT = jit(addbmm_backward_func_input, backend="ms_backend", jit_level="O0")
KBK_ADDBMM_BACKWARD_BATCH1 = jit(addbmm_backward_func_batch1, backend="ms_backend", jit_level="O0")
KBK_ADDBMM_BACKWARD_BATCH2 = jit(addbmm_backward_func_batch2, backend="ms_backend", jit_level="O0")


def _run_forward(mode, input_ms, batch1_ms, batch2_ms, beta=1, alpha=1):
    """Run addbmm forward in pynative or KBK (jit) mode."""
    if mode == "pynative":
        return addbmm_forward_func(input_ms, batch1_ms, batch2_ms, beta=beta, alpha=alpha)
    return KBK_ADDBMM_FORWARD(input_ms, batch1_ms, batch2_ms, beta, alpha)


def _run_backward(mode, input_ms, batch1_ms, batch2_ms, beta=1, alpha=1):
    """Run addbmm backward in pynative or KBK (jit) mode."""
    if mode == "pynative":
        grad_input = addbmm_backward_func_input(input_ms, batch1_ms, batch2_ms, beta, alpha)
        grad_batch1 = addbmm_backward_func_batch1(input_ms, batch1_ms, batch2_ms, beta, alpha)
        grad_batch2 = addbmm_backward_func_batch2(input_ms, batch1_ms, batch2_ms, beta, alpha)
    else:
        grad_input = KBK_ADDBMM_BACKWARD_INPUT(input_ms, batch1_ms, batch2_ms, beta, alpha)
        grad_batch1 = KBK_ADDBMM_BACKWARD_BATCH1(input_ms, batch1_ms, batch2_ms, beta, alpha)
        grad_batch2 = KBK_ADDBMM_BACKWARD_BATCH2(input_ms, batch1_ms, batch2_ms, beta, alpha)
    return grad_input, grad_batch1, grad_batch2


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addbmm_normal(mode):
    """
    Feature: Standard forward and backward functionality for addbmm.
    Description: Test addbmm op with normal inputs.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.random.randn(3, 3).astype(np.float32)
    batch1_np = np.random.randn(5, 3, 4).astype(np.float32)
    batch2_np = np.random.randn(5, 4, 3).astype(np.float32)
    input_ms = ms.Tensor(input_np)
    batch1_ms = ms.Tensor(batch1_np)
    batch2_ms = ms.Tensor(batch2_np)
    input_torch = torch.tensor(input_np)
    batch1_torch = torch.tensor(batch1_np)
    batch2_torch = torch.tensor(batch2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, batch1_ms, batch2_ms)
    expect = generate_expect_forward_output(input_torch, batch1_torch, batch2_torch)
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    # Backward test
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_batch1, expect_grad_batch2 = generate_expect_backward_output(
        input_torch, batch1_torch, batch2_torch, grad
    )
    output_grad_input, output_grad_batch1, output_grad_batch2 = _run_backward(
        mode, input_ms, batch1_ms, batch2_ms
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
    allclose_nparray(expect_grad_batch1.detach().numpy(), output_grad_batch1.asnumpy())
    allclose_nparray(expect_grad_batch2.detach().numpy(), output_grad_batch2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addbmm_with_beta_alpha(mode):
    """
    Feature: Test addbmm with custom beta and alpha values.
    Description: Test addbmm op with different beta and alpha.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.random.randn(2, 2).astype(np.float32)
    batch1_np = np.random.randn(3, 2, 3).astype(np.float32)
    batch2_np = np.random.randn(3, 3, 2).astype(np.float32)
    input_ms = ms.Tensor(input_np)
    batch1_ms = ms.Tensor(batch1_np)
    batch2_ms = ms.Tensor(batch2_np)
    input_torch = torch.tensor(input_np)
    batch1_torch = torch.tensor(batch1_np)
    batch2_torch = torch.tensor(batch2_np)
    beta, alpha = 0.5, 2.0
    # Forward test
    output_ms = _run_forward(mode, input_ms, batch1_ms, batch2_ms, beta=beta, alpha=alpha)
    expect = generate_expect_forward_output(
        input_torch, batch1_torch, batch2_torch, beta=beta, alpha=alpha
    )
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    # Backward test
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_batch1, expect_grad_batch2 = generate_expect_backward_output(
        input_torch, batch1_torch, batch2_torch, grad, beta=beta, alpha=alpha
    )
    output_grad_input, output_grad_batch1, output_grad_batch2 = _run_backward(
        mode, input_ms, batch1_ms, batch2_ms, beta=beta, alpha=alpha
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
    allclose_nparray(expect_grad_batch1.detach().numpy(), output_grad_batch1.asnumpy())
    allclose_nparray(expect_grad_batch2.detach().numpy(), output_grad_batch2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addbmm_dtype_float64(mode):
    """
    Feature: Test addbmm with float64 dtype.
    Description: Test addbmm op with float64 inputs.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.random.randn(2, 2).astype(np.float64)
    batch1_np = np.random.randn(3, 2, 3).astype(np.float64)
    batch2_np = np.random.randn(3, 3, 2).astype(np.float64)
    input_ms = ms.Tensor(input_np)
    batch1_ms = ms.Tensor(batch1_np)
    batch2_ms = ms.Tensor(batch2_np)
    input_torch = torch.tensor(input_np)
    batch1_torch = torch.tensor(batch1_np)
    batch2_torch = torch.tensor(batch2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, batch1_ms, batch2_ms)
    expect = generate_expect_forward_output(input_torch, batch1_torch, batch2_torch)
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    # Backward test
    if needs_backward(np.float64):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_input, expect_grad_batch1, expect_grad_batch2 = generate_expect_backward_output(
            input_torch, batch1_torch, batch2_torch, grad
        )
        output_grad_input, output_grad_batch1, output_grad_batch2 = _run_backward(
            mode, input_ms, batch1_ms, batch2_ms
        )
        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
        allclose_nparray(expect_grad_batch1.detach().numpy(), output_grad_batch1.asnumpy())
        allclose_nparray(expect_grad_batch2.detach().numpy(), output_grad_batch2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addbmm_dtype_int32(mode):
    """
    Feature: Test addbmm with int32 dtype.
    Description: Test addbmm op with int32 inputs.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.random.randint(-5, 5, size=(2, 2)).astype(np.int32)
    batch1_np = np.random.randint(-3, 3, size=(2, 2, 3)).astype(np.int32)
    batch2_np = np.random.randint(-3, 3, size=(2, 3, 2)).astype(np.int32)
    input_ms = ms.Tensor(input_np)
    batch1_ms = ms.Tensor(batch1_np)
    batch2_ms = ms.Tensor(batch2_np)
    input_torch = torch.tensor(input_np)
    batch1_torch = torch.tensor(batch1_np)
    batch2_torch = torch.tensor(batch2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, batch1_ms, batch2_ms)
    expect = generate_expect_forward_output(input_torch, batch1_torch, batch2_torch)
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addbmm_with_nan_inf(mode):
    """
    Feature: Test addbmm with NaN and Inf values.
    Description: Test addbmm op with special values.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.array([[1.0, np.nan], [np.inf, -1.0]], dtype=np.float32)
    batch1_np = np.array([[[1.0, 2.0], [3.0, np.nan]],
                          [[np.inf, 1.0], [2.0, 3.0]],
                          [[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32)
    batch2_np = np.array([[[1.0, 2.0], [3.0, 4.0]],
                          [[1.0, np.inf], [2.0, 3.0]],
                          [[np.nan, 2.0], [3.0, 4.0]]], dtype=np.float32)
    input_ms = ms.Tensor(input_np)
    batch1_ms = ms.Tensor(batch1_np)
    batch2_ms = ms.Tensor(batch2_np)
    input_torch = torch.tensor(input_np)
    batch1_torch = torch.tensor(batch1_np)
    batch2_torch = torch.tensor(batch2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, batch1_ms, batch2_ms)
    expect = generate_expect_forward_output(input_torch, batch1_torch, batch2_torch)
    allclose_nparray(
        expect.detach().numpy(), output_ms.asnumpy(), equal_nan=True
    )
    # Backward test
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_batch1, expect_grad_batch2 = generate_expect_backward_output(
        input_torch, batch1_torch, batch2_torch, grad
    )
    output_grad_input, output_grad_batch1, output_grad_batch2 = _run_backward(
        mode, input_ms, batch1_ms, batch2_ms
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_batch1.detach().numpy(), output_grad_batch1.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_batch2.detach().numpy(), output_grad_batch2.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addbmm_default_params(mode):
    """
    Feature: Test addbmm with default beta and alpha values.
    Description: Test addbmm op with default parameters.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.random.randn(4, 4).astype(np.float32)
    batch1_np = np.random.randn(2, 4, 5).astype(np.float32)
    batch2_np = np.random.randn(2, 5, 4).astype(np.float32)
    input_ms = ms.Tensor(input_np)
    batch1_ms = ms.Tensor(batch1_np)
    batch2_ms = ms.Tensor(batch2_np)
    input_torch = torch.tensor(input_np)
    batch1_torch = torch.tensor(batch1_np)
    batch2_torch = torch.tensor(batch2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, batch1_ms, batch2_ms)
    expect = torch.addbmm(input_torch, batch1_torch, batch2_torch)
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    # Backward test
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_batch1, expect_grad_batch2 = generate_expect_backward_output(
        input_torch, batch1_torch, batch2_torch, grad
    )
    output_grad_input, output_grad_batch1, output_grad_batch2 = _run_backward(
        mode, input_ms, batch1_ms, batch2_ms
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
    allclose_nparray(expect_grad_batch1.detach().numpy(), output_grad_batch1.asnumpy())
    allclose_nparray(expect_grad_batch2.detach().numpy(), output_grad_batch2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addbmm_vmap(mode):
    """
    Feature: Test addbmm with vmap (forward and backward).
    Description: Test addbmm op with vectorization and gradient of vmap(addbmm).
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    def addbmm_func(input_tensor, batch1, batch2):
        return mint.addbmm(input_tensor, batch1, batch2)
    batch_size = 2
    inputs_np = np.random.randn(batch_size, 3, 3).astype(np.float32)
    batch1_np = np.random.randn(batch_size, 4, 3, 4).astype(np.float32)
    batch2_np = np.random.randn(batch_size, 4, 4, 3).astype(np.float32)
    inputs_ms = ms.Tensor(inputs_np)
    batch1_ms = ms.Tensor(batch1_np)
    batch2_ms = ms.Tensor(batch2_np)
    vmapped_func = vmap(addbmm_func, in_axes=(0, 0, 0))
    if mode == "KBK":
        vmapped_func = jit(vmapped_func, backend="ms_backend", jit_level="O0")
    # Forward
    output_ms = vmapped_func(inputs_ms, batch1_ms, batch2_ms)
    inputs_torch = torch.tensor(inputs_np)
    batch1_torch = torch.tensor(batch1_np)
    batch2_torch = torch.tensor(batch2_np)
    expected_outputs = []
    for i in range(batch_size):
        expected_out = torch.addbmm(
            inputs_torch[i], batch1_torch[i], batch2_torch[i]
        )
        expected_outputs.append(expected_out.detach().numpy())
    expected_result = np.stack(expected_outputs)
    allclose_nparray(expected_result, output_ms.asnumpy())
    # Backward: gradient of vmap(addbmm)(...).sum() w.r.t. input, batch1, batch2
    def vmap_forward_sum(inp, b1, b2):
        return vmapped_func(inp, b1, b2).sum()
    vmap_grad = ops.grad(vmap_forward_sum, (0, 1, 2))
    if mode == "KBK":
        vmap_grad = jit(vmap_grad, backend="ms_backend", jit_level="O0")
    output_grad_input, output_grad_batch1, output_grad_batch2 = vmap_grad(
        inputs_ms, batch1_ms, batch2_ms
    )
    inputs_torch_g = torch.tensor(inputs_np, requires_grad=True)
    batch1_torch_g = torch.tensor(batch1_np, requires_grad=True)
    batch2_torch_g = torch.tensor(batch2_np, requires_grad=True)
    expected_outputs_g = []
    for i in range(batch_size):
        expected_out = torch.addbmm(
            inputs_torch_g[i], batch1_torch_g[i], batch2_torch_g[i]
        )
        expected_outputs_g.append(expected_out)
    torch.stack(expected_outputs_g).sum().backward()
    allclose_nparray(
        inputs_torch_g.grad.detach().numpy(), output_grad_input.asnumpy()
    )
    allclose_nparray(
        batch1_torch_g.grad.detach().numpy(), output_grad_batch1.asnumpy()
    )
    allclose_nparray(
        batch2_torch_g.grad.detach().numpy(), output_grad_batch2.asnumpy()
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addbmm_empty_tensor(mode):
    """
    Feature: Empty tensor handling for addbmm operator.
    Description: Test addbmm with empty tensor input (zero-sized dimensions).
    Expectation: Results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    np.random.seed(42)
    # Case 1: batch1 (b, M, 0), batch2 (b, 0, N) -> each batch matmul (M, 0)*(0, N) = (M, N) zeros
    # input (M, N) + sum(zeros) = input
    input_np = np.random.randn(3, 4).astype(np.float32)
    batch1_np = np.random.randn(2, 3, 0).astype(np.float32)
    batch2_np = np.random.randn(2, 0, 4).astype(np.float32)
    input_ms = ms.Tensor(input_np)
    batch1_ms = ms.Tensor(batch1_np)
    batch2_ms = ms.Tensor(batch2_np)
    input_torch = torch.tensor(input_np)
    batch1_torch = torch.tensor(batch1_np)
    batch2_torch = torch.tensor(batch2_np)
    output_ms = _run_forward(mode, input_ms, batch1_ms, batch2_ms)
    expect = generate_expect_forward_output(
        input_torch, batch1_torch, batch2_torch
    )
    assert output_ms.shape == expect.shape
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    # Backward: grad flows through input only (batch matmul part has zero size)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_batch1, expect_grad_batch2 = (
        generate_expect_backward_output(
            input_torch, batch1_torch, batch2_torch, grad
        )
    )
    output_grad_input, output_grad_batch1, output_grad_batch2 = _run_backward(
        mode, input_ms, batch1_ms, batch2_ms
    )
    allclose_nparray(
        expect_grad_input.detach().numpy(), output_grad_input.asnumpy()
    )
    allclose_nparray(
        expect_grad_batch1.detach().numpy(), output_grad_batch1.asnumpy()
    )
    allclose_nparray(
        expect_grad_batch2.detach().numpy(), output_grad_batch2.asnumpy()
    )


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "input_shape, batch1_shape, batch2_shape",
    [
        ((1, 1), (2, 1, 3), (2, 3, 1)),
        ((2, 5), (3, 2, 4), (3, 4, 5)),
        ((4, 3), (1, 4, 6), (1, 6, 3)),
        ((1, 4), (2, 1, 2), (2, 2, 4)),
        ((3, 1), (2, 3, 2), (2, 2, 1)),
    ],
)
def test_addbmm_shape_coverage(mode, input_shape, batch1_shape, batch2_shape):
    """
    Feature: Shape coverage for addbmm.
    Description: Test addbmm with various input/batch shapes (1x1, rectangular, batch=1).
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    np.random.seed(42)
    input_np = np.random.randn(*input_shape).astype(np.float32)
    batch1_np = np.random.randn(*batch1_shape).astype(np.float32)
    batch2_np = np.random.randn(*batch2_shape).astype(np.float32)
    input_ms = ms.Tensor(input_np)
    batch1_ms = ms.Tensor(batch1_np)
    batch2_ms = ms.Tensor(batch2_np)
    input_torch = torch.tensor(input_np)
    batch1_torch = torch.tensor(batch1_np)
    batch2_torch = torch.tensor(batch2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, batch1_ms, batch2_ms)
    expect = generate_expect_forward_output(
        input_torch, batch1_torch, batch2_torch
    )
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    assert output_ms.shape == expect.shape
    # Backward test
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_batch1, expect_grad_batch2 = generate_expect_backward_output(
        input_torch, batch1_torch, batch2_torch, grad
    )
    output_grad_input, output_grad_batch1, output_grad_batch2 = _run_backward(
        mode, input_ms, batch1_ms, batch2_ms
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
    allclose_nparray(expect_grad_batch1.detach().numpy(), output_grad_batch1.asnumpy())
    allclose_nparray(expect_grad_batch2.detach().numpy(), output_grad_batch2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addbmm_batch_size_one(mode):
    """
    Feature: addbmm with batch size 1.
    Description: Test addbmm when batch dimension is 1.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    np.random.seed(43)
    input_np = np.random.randn(3, 4).astype(np.float32)
    batch1_np = np.random.randn(1, 3, 5).astype(np.float32)
    batch2_np = np.random.randn(1, 5, 4).astype(np.float32)
    input_ms = ms.Tensor(input_np)
    batch1_ms = ms.Tensor(batch1_np)
    batch2_ms = ms.Tensor(batch2_np)
    input_torch = torch.tensor(input_np)
    batch1_torch = torch.tensor(batch1_np)
    batch2_torch = torch.tensor(batch2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, batch1_ms, batch2_ms)
    expect = generate_expect_forward_output(
        input_torch, batch1_torch, batch2_torch
    )
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    assert output_ms.shape == (3, 4)
    # Backward test
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_batch1, expect_grad_batch2 = generate_expect_backward_output(
        input_torch, batch1_torch, batch2_torch, grad
    )
    output_grad_input, output_grad_batch1, output_grad_batch2 = _run_backward(
        mode, input_ms, batch1_ms, batch2_ms
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
    allclose_nparray(expect_grad_batch1.detach().numpy(), output_grad_batch1.asnumpy())
    allclose_nparray(expect_grad_batch2.detach().numpy(), output_grad_batch2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addbmm_large_tensor(mode):
    """
    Feature: addbmm with larger tensor sizes.
    Description: Test addbmm with larger M, N, K and batch.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    np.random.seed(44)
    input_np = np.random.randn(32, 32).astype(np.float32)
    batch1_np = np.random.randn(16, 32, 64).astype(np.float32)
    batch2_np = np.random.randn(16, 64, 32).astype(np.float32)
    input_ms = ms.Tensor(input_np)
    batch1_ms = ms.Tensor(batch1_np)
    batch2_ms = ms.Tensor(batch2_np)
    input_torch = torch.tensor(input_np)
    batch1_torch = torch.tensor(batch1_np)
    batch2_torch = torch.tensor(batch2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, batch1_ms, batch2_ms)
    expect = generate_expect_forward_output(
        input_torch, batch1_torch, batch2_torch
    )
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    assert output_ms.shape == (32, 32)
    # Backward test
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_batch1, expect_grad_batch2 = generate_expect_backward_output(
        input_torch, batch1_torch, batch2_torch, grad
    )
    output_grad_input, output_grad_batch1, output_grad_batch2 = _run_backward(
        mode, input_ms, batch1_ms, batch2_ms
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
    allclose_nparray(expect_grad_batch1.detach().numpy(), output_grad_batch1.asnumpy())
    allclose_nparray(expect_grad_batch2.detach().numpy(), output_grad_batch2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["zero", "large", "small"])
def test_addbmm_special_values(mode, special_type):
    """
    Feature: addbmm with special values (zero, large, small).
    Description: Test addbmm with zero, large-magnitude, and small-magnitude inputs.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_shape = (2, 3)
    batch1_shape = (4, 2, 3)
    batch2_shape = (4, 3, 3)
    input_np, batch1_np, batch2_np = generate_addbmm_special_input(
        input_shape, batch1_shape, batch2_shape, special_type
    )
    input_ms = ms.Tensor(input_np)
    batch1_ms = ms.Tensor(batch1_np)
    batch2_ms = ms.Tensor(batch2_np)
    input_torch = torch.tensor(input_np)
    batch1_torch = torch.tensor(batch1_np)
    batch2_torch = torch.tensor(batch2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, batch1_ms, batch2_ms)
    expect = generate_expect_forward_output(
        input_torch, batch1_torch, batch2_torch
    )
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    assert output_ms.shape == expect.shape
    # Backward test
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_batch1, expect_grad_batch2 = generate_expect_backward_output(
        input_torch, batch1_torch, batch2_torch, grad
    )
    output_grad_input, output_grad_batch1, output_grad_batch2 = _run_backward(
        mode, input_ms, batch1_ms, batch2_ms
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
    allclose_nparray(expect_grad_batch1.detach().numpy(), output_grad_batch1.asnumpy())
    allclose_nparray(expect_grad_batch2.detach().numpy(), output_grad_batch2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addbmm_forward_precision(mode):
    """
    Feature: addbmm forward precision with extreme values.
    Description: Test addbmm with float64 and very large/small values.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.array([[1e-10, -1e10], [1e-5, -1e5]], dtype=np.float64)
    batch1_np = np.random.randn(2, 2, 3).astype(np.float64) * 1e-6
    batch2_np = np.random.randn(2, 3, 2).astype(np.float64) * 1e6
    input_ms = ms.Tensor(input_np)
    batch1_ms = ms.Tensor(batch1_np)
    batch2_ms = ms.Tensor(batch2_np)
    input_torch = torch.tensor(input_np)
    batch1_torch = torch.tensor(batch1_np)
    batch2_torch = torch.tensor(batch2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, batch1_ms, batch2_ms)
    expect = generate_expect_forward_output(
        input_torch, batch1_torch, batch2_torch
    )
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    # Backward test
    if needs_backward(np.float64):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_input, expect_grad_batch1, expect_grad_batch2 = generate_expect_backward_output(
            input_torch, batch1_torch, batch2_torch, grad
        )
        output_grad_input, output_grad_batch1, output_grad_batch2 = _run_backward(
            mode, input_ms, batch1_ms, batch2_ms
        )
        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
        allclose_nparray(expect_grad_batch1.detach().numpy(), output_grad_batch1.asnumpy())
        allclose_nparray(expect_grad_batch2.detach().numpy(), output_grad_batch2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [2, 4, 8, 16,32,64,128])
def test_addbmm_vmap_batch_sizes(mode, batch_size):
    """
    Feature: addbmm vmap with varying batch sizes.
    Description: Test addbmm vmap for batch_size 2, 4, 8, 16.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    def addbmm_func(input_tensor, batch1, batch2):
        return mint.addbmm(input_tensor, batch1, batch2)
    inputs_np = np.random.randn(batch_size, 3, 3).astype(np.float32)
    batch1_np = np.random.randn(batch_size, 4, 3, 4).astype(np.float32)
    batch2_np = np.random.randn(batch_size, 4, 4, 3).astype(np.float32)
    inputs_ms = ms.Tensor(inputs_np)
    batch1_ms = ms.Tensor(batch1_np)
    batch2_ms = ms.Tensor(batch2_np)
    vmapped_func = vmap(addbmm_func, in_axes=(0, 0, 0))
    if mode == "KBK":
        vmapped_func = jit(vmapped_func, backend="ms_backend", jit_level="O0")
    output_ms = vmapped_func(inputs_ms, batch1_ms, batch2_ms)
    inputs_torch = torch.tensor(inputs_np)
    batch1_torch = torch.tensor(batch1_np)
    batch2_torch = torch.tensor(batch2_np)
    expected_outputs = []
    for i in range(batch_size):
        expected_out = torch.addbmm(
            inputs_torch[i], batch1_torch[i], batch2_torch[i]
        )
        expected_outputs.append(expected_out.detach().numpy())
    expected_result = np.stack(expected_outputs)
    allclose_nparray(expected_result, output_ms.asnumpy())
    assert output_ms.shape == (batch_size, 3, 3)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addbmm_very_large_tensor(mode):
    """
    Feature: addbmm with very large tensor sizes.
    Description: Test addbmm with (64,64) + (32,64,128),(32,128,64).
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    np.random.seed(45)
    input_np = np.random.randn(64, 64).astype(np.float32)
    batch1_np = np.random.randn(32, 64, 128).astype(np.float32)
    batch2_np = np.random.randn(32, 128, 64).astype(np.float32)
    input_ms = ms.Tensor(input_np)
    batch1_ms = ms.Tensor(batch1_np)
    batch2_ms = ms.Tensor(batch2_np)
    input_torch = torch.tensor(input_np)
    batch1_torch = torch.tensor(batch1_np)
    batch2_torch = torch.tensor(batch2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, batch1_ms, batch2_ms)
    expect = generate_expect_forward_output(
        input_torch, batch1_torch, batch2_torch
    )
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    assert output_ms.shape == (64, 64)
    # Backward test
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_batch1, expect_grad_batch2 = generate_expect_backward_output(
        input_torch, batch1_torch, batch2_torch, grad
    )
    output_grad_input, output_grad_batch1, output_grad_batch2 = _run_backward(
        mode, input_ms, batch1_ms, batch2_ms
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
    allclose_nparray(expect_grad_batch1.detach().numpy(), output_grad_batch1.asnumpy())
    allclose_nparray(expect_grad_batch2.detach().numpy(), output_grad_batch2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
def test_addbmm_dtype_coverage(mode, dtype):
    """
    Feature: addbmm dtype coverage (float32, float64, int32).
    Description: Test addbmm with various dtypes in a single parametrized test.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    np.random.seed(46)
    if np.issubdtype(dtype, np.integer):
        input_np = np.random.randint(-5, 5, size=(2, 3)).astype(dtype)
        batch1_np = np.random.randint(-3, 3, size=(4, 2, 3)).astype(dtype)
        batch2_np = np.random.randint(-3, 3, size=(4, 3, 3)).astype(dtype)
    else:
        input_np = np.random.randn(2, 3).astype(dtype)
        batch1_np = np.random.randn(4, 2, 3).astype(dtype)
        batch2_np = np.random.randn(4, 3, 3).astype(dtype)
    input_ms = ms.Tensor(input_np)
    batch1_ms = ms.Tensor(batch1_np)
    batch2_ms = ms.Tensor(batch2_np)
    input_torch = torch.tensor(input_np)
    batch1_torch = torch.tensor(batch1_np)
    batch2_torch = torch.tensor(batch2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, batch1_ms, batch2_ms)
    expect = generate_expect_forward_output(
        input_torch, batch1_torch, batch2_torch
    )
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    assert output_ms.shape == expect.shape
    # Backward test
    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_input, expect_grad_batch1, expect_grad_batch2 = generate_expect_backward_output(
            input_torch, batch1_torch, batch2_torch, grad
        )
        output_grad_input, output_grad_batch1, output_grad_batch2 = _run_backward(
            mode, input_ms, batch1_ms, batch2_ms
        )
        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
        allclose_nparray(expect_grad_batch1.detach().numpy(), output_grad_batch1.asnumpy())
        allclose_nparray(expect_grad_batch2.detach().numpy(), output_grad_batch2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addbmm_non_contiguous(mode):
    """
    Feature: addbmm with non-contiguous batch tensors.
    Description: Test addbmm when batch1/batch2 are non-contiguous (transpose view).
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    # For addbmm: batch1 (batch, M, K), batch2 (batch, K, N), output (M, N)
    # We'll create non-contiguous by transposing (1, 2) which keeps batch dimension first
    # Start with: batch1 (4, 3, 2), batch2 (4, 2, 3)
    # After transpose(1, 2): batch1 (4, 2, 3) -> M=2, K=3
    #                        batch2 (4, 3, 2) -> K=3, N=2
    # Output will be (M, N) = (2, 2)
    np.random.seed(47)
    batch1_np = np.random.randn(4, 3, 2).astype(dtype)
    batch2_np = np.random.randn(4, 2, 3).astype(dtype)
    input_np = np.random.randn(2, 2).astype(dtype)
    input_torch = torch.tensor(input_np)
    batch1_torch_base = torch.tensor(batch1_np)
    batch2_torch_base = torch.tensor(batch2_np)
    # Transpose (1, 2) to create non-contiguous tensors while keeping batch dimension first
    batch1_torch = batch1_torch_base.transpose(1, 2)  # (4, 2, 3)
    batch2_torch = batch2_torch_base.transpose(1, 2)  # (4, 3, 2)
    assert not batch1_torch.is_contiguous()
    assert not batch2_torch.is_contiguous()
    input_ms = ms.Tensor(input_np)
    batch1_ms_base = ms.Tensor(batch1_np)
    batch2_ms_base = ms.Tensor(batch2_np)
    # Create non-contiguous tensors using mint.transpose
    batch1_ms = mint.transpose(batch1_ms_base, 1, 2)  # (4, 2, 3)
    batch2_ms = mint.transpose(batch2_ms_base, 1, 2)  # (4, 3, 2)
    assert not batch1_ms.is_contiguous()
    assert not batch2_ms.is_contiguous()
    # Forward test
    expect = generate_expect_forward_output(
        input_torch, batch1_torch, batch2_torch
    )
    output_ms = _run_forward(mode, input_ms, batch1_ms, batch2_ms)
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    assert output_ms.shape == (2, 2)
    # Backward test
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_batch1, expect_grad_batch2 = generate_expect_backward_output(
        input_torch, batch1_torch, batch2_torch, grad
    )
    output_grad_input, output_grad_batch1, output_grad_batch2 = _run_backward(
        mode, input_ms, batch1_ms, batch2_ms
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
    allclose_nparray(expect_grad_batch1.detach().numpy(), output_grad_batch1.asnumpy())
    allclose_nparray(expect_grad_batch2.detach().numpy(), output_grad_batch2.asnumpy())
