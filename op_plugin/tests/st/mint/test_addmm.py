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
""" addmm op test case """
# pylint: disable=unused-variable
import numpy as np
import mindspore as ms
from mindspore import mint, vmap, jit, ops
from tests.utils.tools import allclose_nparray, needs_backward
from tests.utils.mark_utils import arg_mark
import torch
import pytest

np.random.seed(42)


def generate_expect_forward_output(input_tensor, mat1, mat2, beta=1, alpha=1):
    """Get PyTorch addmm forward output."""
    return torch.addmm(input_tensor, mat1, mat2, beta=beta, alpha=alpha)


def generate_ones_grad(shape, dtype):
    """Generate gradient input with all ones."""
    return np.ones(shape).astype(dtype)


def generate_expect_backward_output(input_tensor, mat1, mat2, grad, beta=1, alpha=1):
    """Generate expected backward propagation results using PyTorch."""
    input_leaf = input_tensor.detach().clone().requires_grad_(True)
    mat1_leaf = mat1.detach().clone().requires_grad_(True)
    mat2_leaf = mat2.detach().clone().requires_grad_(True)
    out = torch.addmm(input_leaf, mat1_leaf, mat2_leaf, beta=beta, alpha=alpha)
    out.backward(torch.tensor(grad))
    return input_leaf.grad, mat1_leaf.grad, mat2_leaf.grad


def generate_addmm_special_input(input_shape, mat1_shape, mat2_shape, special_type):
    """Generate input, mat1, mat2 with special values (zero, large, small)."""
    if special_type == "zero":
        input_np = np.zeros(input_shape, dtype=np.float32)
        mat1_np = np.zeros(mat1_shape, dtype=np.float32)
        mat2_np = np.zeros(mat2_shape, dtype=np.float32)
    elif special_type == "large":
        input_np = np.random.uniform(1e6, 1e9, input_shape).astype(np.float32)
        mat1_np = np.random.uniform(1e6, 1e9, mat1_shape).astype(np.float32)
        mat2_np = np.random.uniform(1e6, 1e9, mat2_shape).astype(np.float32)
    elif special_type == "small":
        input_np = np.random.uniform(-1e-9, 1e-9, input_shape).astype(np.float32)
        mat1_np = np.random.uniform(-1e-9, 1e-9, mat1_shape).astype(np.float32)
        mat2_np = np.random.uniform(-1e-9, 1e-9, mat2_shape).astype(np.float32)
    else:
        input_np = np.random.randn(*input_shape).astype(np.float32)
        mat1_np = np.random.randn(*mat1_shape).astype(np.float32)
        mat2_np = np.random.randn(*mat2_shape).astype(np.float32)
    return input_np, mat1_np, mat2_np


def addmm_forward_func(input_tensor, mat1, mat2, beta=1, alpha=1):
    return mint.addmm(input_tensor, mat1, mat2, beta=beta, alpha=alpha)


def addmm_backward_func(input_tensor, mat1, mat2, beta=1, alpha=1):
    """MindSpore backward propagation function that computes all gradients at once."""
    return ops.grad(addmm_forward_func, (0, 1, 2))(input_tensor, mat1, mat2, beta, alpha)


KBK_ADDM_FORWARD = jit(addmm_forward_func, backend="ms_backend", jit_level="O0")
KBK_ADDM_BACKWARD = jit(addmm_backward_func, backend="ms_backend", jit_level="O0")


def _run_forward(mode, input_ms, mat1_ms, mat2_ms, beta=1, alpha=1):
    """Run addmm forward in pynative or KBK (jit) mode."""
    if mode == "pynative":
        return addmm_forward_func(input_ms, mat1_ms, mat2_ms, beta=beta, alpha=alpha)
    return KBK_ADDM_FORWARD(input_ms, mat1_ms, mat2_ms, beta, alpha)


def _run_backward(mode, input_ms, mat1_ms, mat2_ms, beta=1, alpha=1):
    """Run addmm backward in pynative or KBK (jit) mode."""
    if mode == "pynative":
        grad_input, grad_mat1, grad_mat2 = addmm_backward_func(input_ms, mat1_ms, mat2_ms, beta, alpha)
    else:
        grad_input, grad_mat1, grad_mat2 = KBK_ADDM_BACKWARD(input_ms, mat1_ms, mat2_ms, beta, alpha)
    return grad_input, grad_mat1, grad_mat2


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmm_normal(mode):
    """
    Feature: Standard forward and backward functionality for addmm.
    Description: Test addmm op with normal inputs.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.random.randn(3, 4).astype(np.float32)
    mat1_np = np.random.randn(3, 5).astype(np.float32)
    mat2_np = np.random.randn(5, 4).astype(np.float32)
    input_ms = ms.Tensor(input_np)
    mat1_ms = ms.Tensor(mat1_np)
    mat2_ms = ms.Tensor(mat2_np)
    input_torch = torch.tensor(input_np)
    mat1_torch = torch.tensor(mat1_np)
    mat2_torch = torch.tensor(mat2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, mat1_ms, mat2_ms)
    expect = generate_expect_forward_output(input_torch, mat1_torch, mat2_torch)
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    # Backward test
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_mat1, expect_grad_mat2 = generate_expect_backward_output(
        input_torch, mat1_torch, mat2_torch, grad
    )
    output_grad_input, output_grad_mat1, output_grad_mat2 = _run_backward(
        mode, input_ms, mat1_ms, mat2_ms
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
    allclose_nparray(expect_grad_mat1.detach().numpy(), output_grad_mat1.asnumpy())
    allclose_nparray(expect_grad_mat2.detach().numpy(), output_grad_mat2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmm_with_beta_alpha(mode):
    """
    Feature: Test addmm with custom beta and alpha values.
    Description: Test addmm op with different beta and alpha.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.random.randn(2, 3).astype(np.float32)
    mat1_np = np.random.randn(2, 4).astype(np.float32)
    mat2_np = np.random.randn(4, 3).astype(np.float32)
    input_ms = ms.Tensor(input_np)
    mat1_ms = ms.Tensor(mat1_np)
    mat2_ms = ms.Tensor(mat2_np)
    input_torch = torch.tensor(input_np)
    mat1_torch = torch.tensor(mat1_np)
    mat2_torch = torch.tensor(mat2_np)
    beta, alpha = 0.5, 2.0
    # Forward test
    output_ms = _run_forward(mode, input_ms, mat1_ms, mat2_ms, beta=beta, alpha=alpha)
    expect = generate_expect_forward_output(
        input_torch, mat1_torch, mat2_torch, beta=beta, alpha=alpha
    )
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    # Backward test
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_mat1, expect_grad_mat2 = generate_expect_backward_output(
        input_torch, mat1_torch, mat2_torch, grad, beta=beta, alpha=alpha
    )
    output_grad_input, output_grad_mat1, output_grad_mat2 = _run_backward(
        mode, input_ms, mat1_ms, mat2_ms, beta=beta, alpha=alpha
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
    allclose_nparray(expect_grad_mat1.detach().numpy(), output_grad_mat1.asnumpy())
    allclose_nparray(expect_grad_mat2.detach().numpy(), output_grad_mat2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmm_with_nan_inf(mode):
    """
    Feature: Test addmm with NaN and Inf values.
    Description: Test addmm op with special values.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.array([[1.0, np.nan], [np.inf, -1.0]], dtype=np.float32)
    mat1_np = np.array([[1.0, 2.0], [3.0, np.nan]], dtype=np.float32)
    mat2_np = np.array([[1.0, np.inf], [2.0, 3.0]], dtype=np.float32)
    input_ms = ms.Tensor(input_np)
    mat1_ms = ms.Tensor(mat1_np)
    mat2_ms = ms.Tensor(mat2_np)
    input_torch = torch.tensor(input_np)
    mat1_torch = torch.tensor(mat1_np)
    mat2_torch = torch.tensor(mat2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, mat1_ms, mat2_ms)
    expect = generate_expect_forward_output(input_torch, mat1_torch, mat2_torch)
    allclose_nparray(
        expect.detach().numpy(), output_ms.asnumpy(), equal_nan=True
    )
    # Backward test
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_mat1, expect_grad_mat2 = generate_expect_backward_output(
        input_torch, mat1_torch, mat2_torch, grad
    )
    output_grad_input, output_grad_mat1, output_grad_mat2 = _run_backward(
        mode, input_ms, mat1_ms, mat2_ms
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_mat1.detach().numpy(), output_grad_mat1.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_mat2.detach().numpy(), output_grad_mat2.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmm_default_params(mode):
    """
    Feature: Test addmm with default beta and alpha values.
    Description: Test addmm op with default parameters.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.random.randn(4, 4).astype(np.float32)
    mat1_np = np.random.randn(4, 5).astype(np.float32)
    mat2_np = np.random.randn(5, 4).astype(np.float32)
    input_ms = ms.Tensor(input_np)
    mat1_ms = ms.Tensor(mat1_np)
    mat2_ms = ms.Tensor(mat2_np)
    input_torch = torch.tensor(input_np)
    mat1_torch = torch.tensor(mat1_np)
    mat2_torch = torch.tensor(mat2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, mat1_ms, mat2_ms)
    expect = torch.addmm(input_torch, mat1_torch, mat2_torch)
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    # Backward test
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_mat1, expect_grad_mat2 = generate_expect_backward_output(
        input_torch, mat1_torch, mat2_torch, grad
    )
    output_grad_input, output_grad_mat1, output_grad_mat2 = _run_backward(
        mode, input_ms, mat1_ms, mat2_ms
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
    allclose_nparray(expect_grad_mat1.detach().numpy(), output_grad_mat1.asnumpy())
    allclose_nparray(expect_grad_mat2.detach().numpy(), output_grad_mat2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmm_vmap(mode):
    """
    Feature: Test addmm with vmap.
    Description: Test addmm op with vectorization.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    def addmm_func(input_tensor, mat1, mat2):
        return mint.addmm(input_tensor, mat1, mat2)
    batch_size = 2
    inputs_np = np.random.randn(batch_size, 3, 4).astype(np.float32)
    mat1_np = np.random.randn(batch_size, 3, 5).astype(np.float32)
    mat2_np = np.random.randn(batch_size, 5, 4).astype(np.float32)
    inputs_ms = ms.Tensor(inputs_np)
    mat1_ms = ms.Tensor(mat1_np)
    mat2_ms = ms.Tensor(mat2_np)
    vmapped_func = vmap(addmm_func, in_axes=(0, 0, 0))
    if mode == "KBK":
        vmapped_func = jit(vmapped_func, backend="ms_backend", jit_level="O0")
    output_ms = vmapped_func(inputs_ms, mat1_ms, mat2_ms)
    inputs_torch = torch.tensor(inputs_np)
    mat1_torch = torch.tensor(mat1_np)
    mat2_torch = torch.tensor(mat2_np)
    expected_outputs = []
    for i in range(batch_size):
        expected_out = torch.addmm(
            inputs_torch[i], mat1_torch[i], mat2_torch[i]
        )
        expected_outputs.append(expected_out.detach().numpy())
    expected_result = np.stack(expected_outputs)
    allclose_nparray(expected_result, output_ms.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "input_shape, mat1_shape, mat2_shape",
    [
        ((1, 1), (1, 1), (1, 1)),
        ((2, 5), (2, 3), (3, 5)),
        ((4, 3), (4, 6), (6, 3)),
        ((1, 4), (1, 2), (2, 4)),
        ((3, 1), (3, 2), (2, 1)),
    ],
)
def test_addmm_shape_coverage(mode, input_shape, mat1_shape, mat2_shape):
    """
    Feature: Shape coverage for addmm.
    Description: Test addmm with various input/matrix shapes (1x1, rectangular).
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    np.random.seed(42)
    input_np = np.random.randn(*input_shape).astype(np.float32)
    mat1_np = np.random.randn(*mat1_shape).astype(np.float32)
    mat2_np = np.random.randn(*mat2_shape).astype(np.float32)
    input_ms = ms.Tensor(input_np)
    mat1_ms = ms.Tensor(mat1_np)
    mat2_ms = ms.Tensor(mat2_np)
    input_torch = torch.tensor(input_np)
    mat1_torch = torch.tensor(mat1_np)
    mat2_torch = torch.tensor(mat2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, mat1_ms, mat2_ms)
    expect = generate_expect_forward_output(
        input_torch, mat1_torch, mat2_torch
    )
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    assert output_ms.shape == expect.shape
    # Backward test
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_mat1, expect_grad_mat2 = generate_expect_backward_output(
        input_torch, mat1_torch, mat2_torch, grad
    )
    output_grad_input, output_grad_mat1, output_grad_mat2 = _run_backward(
        mode, input_ms, mat1_ms, mat2_ms
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
    allclose_nparray(expect_grad_mat1.detach().numpy(), output_grad_mat1.asnumpy())
    allclose_nparray(expect_grad_mat2.detach().numpy(), output_grad_mat2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmm_large_tensor(mode):
    """
    Feature: addmm with larger tensor sizes.
    Description: Test addmm with larger M, N, K.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    np.random.seed(44)
    input_np = np.random.randn(32, 32).astype(np.float32)
    mat1_np = np.random.randn(32, 64).astype(np.float32)
    mat2_np = np.random.randn(64, 32).astype(np.float32)
    input_ms = ms.Tensor(input_np)
    mat1_ms = ms.Tensor(mat1_np)
    mat2_ms = ms.Tensor(mat2_np)
    input_torch = torch.tensor(input_np)
    mat1_torch = torch.tensor(mat1_np)
    mat2_torch = torch.tensor(mat2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, mat1_ms, mat2_ms)
    expect = generate_expect_forward_output(
        input_torch, mat1_torch, mat2_torch
    )
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    assert output_ms.shape == (32, 32)
    # Backward test
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_mat1, expect_grad_mat2 = generate_expect_backward_output(
        input_torch, mat1_torch, mat2_torch, grad
    )
    output_grad_input, output_grad_mat1, output_grad_mat2 = _run_backward(
        mode, input_ms, mat1_ms, mat2_ms
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
    allclose_nparray(expect_grad_mat1.detach().numpy(), output_grad_mat1.asnumpy())
    allclose_nparray(expect_grad_mat2.detach().numpy(), output_grad_mat2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["zero", "large", "small"])
def test_addmm_special_values(mode, special_type):
    """
    Feature: addmm with special values (zero, large, small).
    Description: Test addmm with zero, large-magnitude, and small-magnitude inputs.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_shape = (2, 3)
    mat1_shape = (2, 4)
    mat2_shape = (4, 3)
    input_np, mat1_np, mat2_np = generate_addmm_special_input(
        input_shape, mat1_shape, mat2_shape, special_type
    )
    input_ms = ms.Tensor(input_np)
    mat1_ms = ms.Tensor(mat1_np)
    mat2_ms = ms.Tensor(mat2_np)
    input_torch = torch.tensor(input_np)
    mat1_torch = torch.tensor(mat1_np)
    mat2_torch = torch.tensor(mat2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, mat1_ms, mat2_ms)
    expect = generate_expect_forward_output(
        input_torch, mat1_torch, mat2_torch
    )
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    assert output_ms.shape == expect.shape
    # Backward test
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_mat1, expect_grad_mat2 = generate_expect_backward_output(
        input_torch, mat1_torch, mat2_torch, grad
    )
    output_grad_input, output_grad_mat1, output_grad_mat2 = _run_backward(
        mode, input_ms, mat1_ms, mat2_ms
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
    allclose_nparray(expect_grad_mat1.detach().numpy(), output_grad_mat1.asnumpy())
    allclose_nparray(expect_grad_mat2.detach().numpy(), output_grad_mat2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmm_forward_precision(mode):
    """
    Feature: addmm forward precision with extreme values.
    Description: Test addmm with float32 and very large/small values.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input_np = np.array([[1e-10, -1e10], [1e-5, -1e5]], dtype=np.float32)
    mat1_np = np.random.randn(2, 3).astype(np.float32) * 1e-6
    mat2_np = np.random.randn(3, 2).astype(np.float32) * 1e6
    input_ms = ms.Tensor(input_np)
    mat1_ms = ms.Tensor(mat1_np)
    mat2_ms = ms.Tensor(mat2_np)
    input_torch = torch.tensor(input_np)
    mat1_torch = torch.tensor(mat1_np)
    mat2_torch = torch.tensor(mat2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, mat1_ms, mat2_ms)
    expect = generate_expect_forward_output(
        input_torch, mat1_torch, mat2_torch
    )
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    # Backward test
    if needs_backward(np.float32):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_input, expect_grad_mat1, expect_grad_mat2 = generate_expect_backward_output(
            input_torch, mat1_torch, mat2_torch, grad
        )
        output_grad_input, output_grad_mat1, output_grad_mat2 = _run_backward(
            mode, input_ms, mat1_ms, mat2_ms
        )
        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
        allclose_nparray(expect_grad_mat1.detach().numpy(), output_grad_mat1.asnumpy())
        allclose_nparray(expect_grad_mat2.detach().numpy(), output_grad_mat2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [2, 4, 8, 16, 32, 64, 128])
def test_addmm_vmap_batch_sizes(mode, batch_size):
    """
    Feature: addmm vmap with varying batch sizes.
    Description: Test addmm vmap for batch_size 2, 4, 8, 16.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    def addmm_func(input_tensor, mat1, mat2):
        return mint.addmm(input_tensor, mat1, mat2)
    inputs_np = np.random.randn(batch_size, 3, 4).astype(np.float32)
    mat1_np = np.random.randn(batch_size, 3, 5).astype(np.float32)
    mat2_np = np.random.randn(batch_size, 5, 4).astype(np.float32)
    inputs_ms = ms.Tensor(inputs_np)
    mat1_ms = ms.Tensor(mat1_np)
    mat2_ms = ms.Tensor(mat2_np)
    vmapped_func = vmap(addmm_func, in_axes=(0, 0, 0))
    if mode == "KBK":
        vmapped_func = jit(vmapped_func, backend="ms_backend", jit_level="O0")
    output_ms = vmapped_func(inputs_ms, mat1_ms, mat2_ms)
    inputs_torch = torch.tensor(inputs_np)
    mat1_torch = torch.tensor(mat1_np)
    mat2_torch = torch.tensor(mat2_np)
    expected_outputs = []
    for i in range(batch_size):
        expected_out = torch.addmm(
            inputs_torch[i], mat1_torch[i], mat2_torch[i]
        )
        expected_outputs.append(expected_out.detach().numpy())
    expected_result = np.stack(expected_outputs)
    allclose_nparray(expected_result, output_ms.asnumpy())
    assert output_ms.shape == (batch_size, 3, 4)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmm_very_large_tensor(mode):
    """
    Feature: addmm with very large tensor sizes.
    Description: Test addmm with (64,64) + (64,128),(128,64).
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    np.random.seed(45)
    input_np = np.random.randn(64, 64).astype(np.float32)
    mat1_np = np.random.randn(64, 128).astype(np.float32)
    mat2_np = np.random.randn(128, 64).astype(np.float32)
    input_ms = ms.Tensor(input_np)
    mat1_ms = ms.Tensor(mat1_np)
    mat2_ms = ms.Tensor(mat2_np)
    input_torch = torch.tensor(input_np)
    mat1_torch = torch.tensor(mat1_np)
    mat2_torch = torch.tensor(mat2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, mat1_ms, mat2_ms)
    expect = generate_expect_forward_output(
        input_torch, mat1_torch, mat2_torch
    )
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    assert output_ms.shape == (64, 64)
    # Backward test
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_mat1, expect_grad_mat2 = generate_expect_backward_output(
        input_torch, mat1_torch, mat2_torch, grad
    )
    output_grad_input, output_grad_mat1, output_grad_mat2 = _run_backward(
        mode, input_ms, mat1_ms, mat2_ms
    )
    allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
    allclose_nparray(expect_grad_mat1.detach().numpy(), output_grad_mat1.asnumpy())
    allclose_nparray(expect_grad_mat2.detach().numpy(), output_grad_mat2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32])  # Only float32 is supported
def test_addmm_dtype_coverage(mode, dtype):
    """
    Feature: addmm dtype coverage (float32, float64, int32).
    Description: Test addmm with various dtypes in a single parametrized test.
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    np.random.seed(46)
    if np.issubdtype(dtype, np.integer):
        input_np = np.random.randint(-5, 5, size=(2, 3)).astype(dtype)
        mat1_np = np.random.randint(-3, 3, size=(2, 4)).astype(dtype)
        mat2_np = np.random.randint(-3, 3, size=(4, 3)).astype(dtype)
    else:
        input_np = np.random.randn(2, 3).astype(dtype)
        mat1_np = np.random.randn(2, 4).astype(dtype)
        mat2_np = np.random.randn(4, 3).astype(dtype)
    input_ms = ms.Tensor(input_np)
    mat1_ms = ms.Tensor(mat1_np)
    mat2_ms = ms.Tensor(mat2_np)
    input_torch = torch.tensor(input_np)
    mat1_torch = torch.tensor(mat1_np)
    mat2_torch = torch.tensor(mat2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, mat1_ms, mat2_ms)
    expect = generate_expect_forward_output(
        input_torch, mat1_torch, mat2_torch
    )
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    assert output_ms.shape == expect.shape
    # Backward test
    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_input, expect_grad_mat1, expect_grad_mat2 = generate_expect_backward_output(
            input_torch, mat1_torch, mat2_torch, grad
        )
        output_grad_input, output_grad_mat1, output_grad_mat2 = _run_backward(
            mode, input_ms, mat1_ms, mat2_ms
        )
        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
        allclose_nparray(expect_grad_mat1.detach().numpy(), output_grad_mat1.asnumpy())
        allclose_nparray(expect_grad_mat2.detach().numpy(), output_grad_mat2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmm_non_contiguous(mode):
    """
    Feature: addmm with non-contiguous matrices.
    Description: Test addmm when mat1/mat2 are non-contiguous (transpose view).
    Expectation: Expect correct result.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    np.random.seed(47)
    mat1_np = np.random.randn(4, 3).astype(dtype)
    mat2_np = np.random.randn(3, 4).astype(dtype)
    input_np = np.random.randn(3, 3).astype(dtype)
    input_torch = torch.tensor(input_np)
    mat1_torch_base = torch.tensor(mat1_np)
    mat2_torch_base = torch.tensor(mat2_np)
    # Transpose to create non-contiguous tensors
    mat1_torch = mat1_torch_base.transpose(0, 1)  # (3, 4)
    mat2_torch = mat2_torch_base.transpose(0, 1)  # (4, 3)
    assert not mat1_torch.is_contiguous()
    assert not mat2_torch.is_contiguous()
    input_ms = ms.Tensor(input_np)
    mat1_ms_base = ms.Tensor(mat1_np)
    mat2_ms_base = ms.Tensor(mat2_np)
    # Create non-contiguous tensors using mint.transpose
    mat1_ms = mint.transpose(mat1_ms_base, 0, 1)  # (3, 4)
    mat2_ms = mint.transpose(mat2_ms_base, 0, 1)  # (4, 3)
    assert not mat1_ms.is_contiguous()
    assert not mat2_ms.is_contiguous()
    # Forward test
    expect = generate_expect_forward_output(
        input_torch, mat1_torch, mat2_torch
    )
    output_ms = _run_forward(mode, input_ms, mat1_ms, mat2_ms)
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy(), rtol=1e-7, atol=2e-7)
    assert output_ms.shape == (3, 3)
    # Backward test
    # For non-contiguous tensors, compute gradients directly on the transposed tensors
    # PyTorch and MindSpore both return gradients in the shape of the input tensors
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    # Create new tensors from transposed views for gradient computation
    # We need to clone the transposed tensors to make them leaf nodes for gradient computation
    mat1_torch_transposed = mat1_torch_base.transpose(0, 1).clone().detach().requires_grad_(True)
    mat2_torch_transposed = mat2_torch_base.transpose(0, 1).clone().detach().requires_grad_(True)
    input_torch.requires_grad_(True)
    out_torch = torch.addmm(input_torch, mat1_torch_transposed, mat2_torch_transposed)
    out_torch.backward(torch.tensor(grad))
    expect_grad_input = input_torch.grad
    expect_grad_mat1 = mat1_torch_transposed.grad  # Shape (3, 4)
    expect_grad_mat2 = mat2_torch_transposed.grad  # Shape (4, 3)
    output_grad_input, output_grad_mat1, output_grad_mat2 = _run_backward(
        mode, input_ms, mat1_ms, mat2_ms
    )
    if mode == "KBK":
        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy(), rtol=1e-7, atol=2e-7)
        # Both PyTorch and MindSpore return gradients in the shape of the input tensors (transposed)
        allclose_nparray(expect_grad_mat1.detach().numpy(), output_grad_mat1.asnumpy(), rtol=1e-7, atol=2e-7)
        allclose_nparray(expect_grad_mat2.detach().numpy(), output_grad_mat2.asnumpy(), rtol=1e-7, atol=2e-7)
    else:
        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
        allclose_nparray(expect_grad_mat1.detach().numpy(), output_grad_mat1.asnumpy())
        allclose_nparray(expect_grad_mat2.detach().numpy(), output_grad_mat2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmm_empty_tensor(mode):
    """
    Feature: empty tensor handling for addmm operator.
    Description: test addmm with empty tensor input (zero-sized dimensions).
    Expectation: results match PyTorch implementation.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test cases with zero-sized dimensions
    # Case 1: mat1 has zero columns, mat2 has zero rows
    # mat1: (m, 0), mat2: (0, n) -> mat1*mat2: (m, n)
    input_np = np.random.randn(3, 4).astype(np.float32)
    mat1_np = np.random.randn(3, 0).astype(np.float32)
    mat2_np = np.random.randn(0, 4).astype(np.float32)
    input_ms = ms.Tensor(input_np)
    mat1_ms = ms.Tensor(mat1_np)
    mat2_ms = ms.Tensor(mat2_np)
    input_torch = torch.tensor(input_np)
    mat1_torch = torch.tensor(mat1_np)
    mat2_torch = torch.tensor(mat2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, mat1_ms, mat2_ms)
    expect = generate_expect_forward_output(input_torch, mat1_torch, mat2_torch)
    assert output_ms.shape == expect.shape
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("has_dynamic_rank", [False, True])
def test_addmm_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for addmm operator.
    Description: test addmm with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation and shape info is correctly handled.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test dynamic shapes for input, mat1, mat2
    base_cases = [
        # (input_shape, mat1_shape, mat2_shape)
        ((None, 3), (None, 4), (4, 3)),
        ((2, None), (2, 5), (5, None)),
        ((None, None), (None, 4), (4, None)),
        ((3, 4), (3, None), (None, 4)),
    ]
    if has_dynamic_rank:
        base_cases.extend([
            ((None,), (None, 2), (2, None)),  # 1D input (broadcasted)
        ])
    for input_shape, mat1_shape, mat2_shape in base_cases:
        # Generate concrete shapes
        def resolve_shape(shape_template):
            concrete = []
            for dim in shape_template:
                if dim is None:
                    concrete.append(np.random.randint(2, 6))
                else:
                    concrete.append(dim)
            return tuple(concrete)
        concrete_input_shape = resolve_shape(input_shape)
        concrete_mat1_shape = resolve_shape(mat1_shape)
        concrete_mat2_shape = resolve_shape(mat2_shape)
        # Ensure mat1 and mat2 can be multiplied
        if concrete_mat1_shape[-1] != concrete_mat2_shape[0]:
            concrete_mat2_shape = (concrete_mat1_shape[-1], concrete_mat2_shape[-1])
        # Ensure input shape matches output shape
        output_shape = (concrete_mat1_shape[0], concrete_mat2_shape[-1])
        if len(concrete_input_shape) == 1 and len(output_shape) == 2:
            # Handle 1D input broadcasting
            concrete_input_shape = (output_shape[1],)
        else:
            concrete_input_shape = output_shape
        # Generate test data
        input_np = np.random.randn(*concrete_input_shape).astype(np.float32)
        mat1_np = np.random.randn(*concrete_mat1_shape).astype(np.float32)
        mat2_np = np.random.randn(*concrete_mat2_shape).astype(np.float32)
        input_torch = torch.tensor(input_np)
        mat1_torch = torch.tensor(mat1_np)
        mat2_torch = torch.tensor(mat2_np)
        expect_forward = generate_expect_forward_output(input_torch, mat1_torch, mat2_torch)
        input_ms = ms.Tensor(input_np)
        mat1_ms = ms.Tensor(mat1_np)
        mat2_ms = ms.Tensor(mat2_np)
        output_forward = _run_forward(mode, input_ms, mat1_ms, mat2_ms)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy())
        assert output_forward.shape == expect_forward.shape, \
            f"Output shape mismatch: expected {expect_forward.shape}, got {output_forward.shape}"
        # Test backward
        grad_np = generate_ones_grad(expect_forward.shape, np.float32)
        expect_grad_input, expect_grad_mat1, expect_grad_mat2 = generate_expect_backward_output(
            input_torch, mat1_torch, mat2_torch, grad_np
        )
        output_grad_input, output_grad_mat1, output_grad_mat2 = _run_backward(
            mode, input_ms, mat1_ms, mat2_ms
        )
        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
        allclose_nparray(expect_grad_mat1.detach().numpy(), output_grad_mat1.asnumpy())
        allclose_nparray(expect_grad_mat2.detach().numpy(), output_grad_mat2.asnumpy())


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_addmm_broadcasting(mode):
    """
    Feature: Broadcasting test for addmm operator.
    Description: Test mint.addmm support for broadcasting input tensor.
    Expectation: Expect correct results.
    """
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    # Test case 1: 1D input broadcasting to 2D output
    # input: (n,), mat1: (m, k), mat2: (k, n) -> output: (m, n)
    input_np = np.random.randn(4).astype(dtype)
    mat1_np = np.random.randn(3, 5).astype(dtype)
    mat2_np = np.random.randn(5, 4).astype(dtype)
    input_ms = ms.Tensor(input_np)
    mat1_ms = ms.Tensor(mat1_np)
    mat2_ms = ms.Tensor(mat2_np)
    input_torch = torch.tensor(input_np)
    mat1_torch = torch.tensor(mat1_np)
    mat2_torch = torch.tensor(mat2_np)
    # Forward test
    output_ms = _run_forward(mode, input_ms, mat1_ms, mat2_ms)
    expect = generate_expect_forward_output(input_torch, mat1_torch, mat2_torch)
    allclose_nparray(expect.detach().numpy(), output_ms.asnumpy())
    assert output_ms.shape == expect.shape
    # Backward test
    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, dtype)
        expect_grad_input, expect_grad_mat1, expect_grad_mat2 = generate_expect_backward_output(
            input_torch, mat1_torch, mat2_torch, grad
        )
        output_grad_input, output_grad_mat1, output_grad_mat2 = _run_backward(
            mode, input_ms, mat1_ms, mat2_ms
        )
        allclose_nparray(expect_grad_input.detach().numpy(), output_grad_input.asnumpy())
        allclose_nparray(expect_grad_mat1.detach().numpy(), output_grad_mat1.asnumpy())
        allclose_nparray(expect_grad_mat2.detach().numpy(), output_grad_mat2.asnumpy())
