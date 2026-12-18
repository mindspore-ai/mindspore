#!/usr/bin/env python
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
""" mint.nn.functional.unfold operator test cases """
# pylint: disable=unused-variable,import-error,too-many-locals
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, jit, vmap, ops
import torch
import torch.nn.functional as F
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def _set_mode(mode):
    """Set MindSpore context mode."""
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_random_input(shape, dtype):
    """Generate random input data."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def _run_unfold_forward_backward(ms_x, forward_fn, mode):
    """Run forward and backward for unfold."""
    def grad_fn_inner(x):
        return forward_fn(x).sum()

    if mode == "pynative":
        ms_out = forward_fn(ms_x)
        grad_fn = ops.grad(grad_fn_inner, (0,))
        ms_grad = grad_fn(ms_x)
    else:
        ms_out = jit(forward_fn, backend="ms_backend", jit_level="O0")(ms_x)
        grad_fn = jit(ops.grad(grad_fn_inner, (0,)), backend="ms_backend", jit_level="O0")
        ms_grad = grad_fn(ms_x)
    return ms_out, ms_grad


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_unfold_std(mode):
    """
    Feature: Standard forward and backward features for mint.nn.functional.unfold.
    Description: Test standard forward and backward functionality.
    Expectation: Results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((2, 3, 8, 8), np.float32)

    # PyTorch reference
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = F.unfold(torch_x, kernel_size=3)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)

    def forward_fn(x):
        return mint.nn.functional.unfold(x, kernel_size=3)

    ms_out, ms_grad = _run_unfold_forward_backward(ms_x, forward_fn, mode)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_unfold_with_params(mode):
    """
    Feature: Unfold with stride, padding, dilation.
    Description: Test Unfold with various parameters.
    Expectation: Results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((2, 4, 16, 16), np.float32)

    # PyTorch reference
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = F.unfold(torch_x, kernel_size=(3, 3), stride=2, padding=1, dilation=1)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)

    def forward_fn(x):
        return mint.nn.functional.unfold(x, kernel_size=(3, 3), stride=2, padding=1, dilation=1)

    ms_out, ms_grad = _run_unfold_forward_backward(ms_x, forward_fn, mode)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_unfold_dilation(mode):
    """
    Feature: Unfold with dilation.
    Description: Test Unfold with dilation parameter.
    Expectation: Results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((1, 2, 10, 10), np.float32)

    # PyTorch reference
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = F.unfold(torch_x, kernel_size=3, dilation=2)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)

    def forward_fn(x):
        return mint.nn.functional.unfold(x, kernel_size=3, dilation=2)

    ms_out, ms_grad = _run_unfold_forward_backward(ms_x, forward_fn, mode)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_nn_unfold_dtype_coverage(mode, dtype):
    """
    Feature: Data type coverage test for mint.nn.functional.unfold.
    Description: Test Unfold with various data types.
    Expectation: Results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((2, 3, 8, 8), dtype)

    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_dtype = torch_dtype_map.get(dtype, torch.float32)

    # PyTorch reference
    torch_x = torch.tensor(x_np, dtype=torch_dtype, requires_grad=True)
    torch_out = F.unfold(torch_x, kernel_size=3)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)

    def forward_fn(x):
        return mint.nn.functional.unfold(x, kernel_size=3)

    ms_out, ms_grad = _run_unfold_forward_backward(ms_x, forward_fn, mode)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(0, 3, 8, 8), (0, 1, 4, 4)])
def test_nn_unfold_empty_tensor(mode, shape):
    """
    Feature: Empty tensor support for mint.nn.functional.unfold.
    Description: Test Unfold with empty batch tensors (batch=0).
    Expectation: Output shape matches expected; no errors.
    Note: PyTorch only supports batch=0 empty tensors, not zero spatial dimensions.
    """
    _set_mode(mode)
    x_np = generate_random_input(shape, np.float32)

    # PyTorch reference
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = F.unfold(torch_x, kernel_size=2)
    expect = torch_out.detach().numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)

    def forward_fn(x):
        return mint.nn.functional.unfold(x, kernel_size=2)

    if mode == "pynative":
        ms_out = forward_fn(ms_x)
    else:
        ms_out = jit(forward_fn, backend="ms_backend", jit_level="O0")(ms_x)

    assert ms_out.shape == expect.shape
    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_unfold_inf_nan(mode):
    """
    Feature: Inf/NaN input support for mint.nn.functional.unfold.
    Description: Test Unfold with inf and nan values.
    Expectation: Output preserves inf/nan values.
    """
    _set_mode(mode)
    x_np = np.array([[[[np.inf, -np.inf, np.nan, 2.0],
                       [1.0, 2.0, 3.0, 4.0],
                       [-1.0, -2.0, -3.0, -4.0],
                       [0.5, 0.5, 0.5, 0.5]]]], dtype=np.float32)

    # PyTorch reference
    torch_x = torch.tensor(x_np)
    torch_out = F.unfold(torch_x, kernel_size=2)
    expect = torch_out.detach().numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)

    def forward_fn(x):
        return mint.nn.functional.unfold(x, kernel_size=2)

    if mode == "pynative":
        ms_out = forward_fn(ms_x)
    else:
        ms_out = jit(forward_fn, backend="ms_backend", jit_level="O0")(ms_x)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_unfold_non_contiguous(mode):
    """
    Feature: Non-contiguous input support for mint.nn.functional.unfold.
    Description: Test Unfold with transposed (non-contiguous) input.
    Expectation: Results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((2, 8, 8, 3), np.float32)

    # Create non-contiguous input via transpose
    # (N, H, W, C) -> (N, C, H, W)
    torch_x_base = torch.tensor(x_np)
    torch_x = torch_x_base.permute(0, 3, 1, 2)
    torch_x.requires_grad = True
    torch_out = F.unfold(torch_x, kernel_size=3)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np).transpose(0, 3, 1, 2)

    def forward_fn(x):
        return mint.nn.functional.unfold(x, kernel_size=3)

    ms_out, ms_grad = _run_unfold_forward_backward(ms_x, forward_fn, mode)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_nn_unfold_vmap(mode, batch_size):
    """
    Feature: vmap support for mint.nn.functional.unfold.
    Description: Validate output shape with vmap over batch.
    Expectation: Results match PyTorch batch processing.
    """
    _set_mode(mode)
    x_np = generate_random_input((batch_size, 3, 8, 8), np.float32)

    # PyTorch reference
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = F.unfold(torch_x, kernel_size=3)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)

    def unfold_single(x):
        # Unfold expects 4D input, we need to add batch dim for single sample
        x_expanded = x.unsqueeze(0)
        return mint.nn.functional.unfold(x_expanded, kernel_size=3).squeeze(0)

    vmap_unfold = vmap(unfold_single, in_axes=0)
    if mode == "KBK":
        vmap_unfold = jit(vmap_unfold, backend="ms_backend", jit_level="O0")
    ms_out = vmap_unfold(ms_x)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)

    # Backward test
    def forward_sum(x):
        return vmap_unfold(x).sum()

    grad_fn = ops.grad(forward_sum, (0,))
    if mode == "KBK":
        grad_fn = jit(grad_fn, backend="ms_backend", jit_level="O0")
    ms_grad = grad_fn(ms_x)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
def test_nn_unfold_dynamic_shape():
    """
    Feature: Dynamic shape support for mint.nn.functional.unfold.
    Description: Validate output shape in GRAPH_MODE with dynamic shapes.
    Expectation: Output shape matches expected.
    """
    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    class UnfoldNet(ms.nn.Cell):
        """Network for dynamic shape unfold."""
        # pylint: disable=too-few-public-methods
        def construct(self, x):
            """Forward function."""
            return mint.nn.functional.unfold(x, kernel_size=3)

    net = UnfoldNet()
    x_dyn = ms.Tensor(shape=[None, None, None, None], dtype=ms.float32)
    net.set_inputs(x_dyn)

    for shape in [(2, 3, 8, 8), (4, 5, 10, 10), (1, 2, 12, 12)]:
        x_np = generate_random_input(shape, np.float32)
        ms_x = ms.Tensor(x_np)
        ms_out = net(ms_x)

        # Calculate expected output shape
        # Output: (N, C * kernel_size^2, L) where L = (H-K+1) * (W-K+1)
        n, c, h, w = shape
        k = 3  # kernel_size
        expected_l = (h - k + 1) * (w - k + 1)
        expected_shape = (n, c * k * k, expected_l)

        assert ms_out.shape == expected_shape

        # Verify against PyTorch
        torch_x = torch.tensor(x_np)
        torch_out = F.unfold(torch_x, kernel_size=3)
        allclose_nparray(torch_out.numpy(), ms_out.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_unfold_asymmetric_kernel(mode):
    """
    Feature: Asymmetric kernel size for mint.nn.functional.unfold.
    Description: Test Unfold with non-square kernel.
    Expectation: Results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((2, 3, 10, 10), np.float32)

    # PyTorch reference
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = F.unfold(torch_x, kernel_size=(2, 4), stride=(1, 2), padding=(0, 1))
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)

    def forward_fn(x):
        return mint.nn.functional.unfold(x, kernel_size=(2, 4), stride=(1, 2), padding=(0, 1))

    ms_out, ms_grad = _run_unfold_forward_backward(ms_x, forward_fn, mode)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_unfold_large_tensor(mode):
    """
    Feature: Large tensor handling test for mint.nn.functional.unfold.
    Description: Test Unfold with large tensors.
    Expectation: Results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((4, 64, 32, 32), np.float32)

    # PyTorch reference
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = F.unfold(torch_x, kernel_size=5, stride=2, padding=2)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)

    def forward_fn(x):
        return mint.nn.functional.unfold(x, kernel_size=5, stride=2, padding=2)

    ms_out, ms_grad = _run_unfold_forward_backward(ms_x, forward_fn, mode)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_unfold_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu for mint.nn.functional.unfold.
    Description: Test zero bias between mint.nn.functional.unfold and torch_cpu results.
    Expectation: Complete consistency with torch_cpu results.
    """
    _set_mode(mode)
    x_np = generate_random_input((2, 4, 8, 8), np.float32)

    # PyTorch reference
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = F.unfold(torch_x, kernel_size=3, stride=1, padding=1, dilation=1)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)

    def forward_fn(x):
        return mint.nn.functional.unfold(x, kernel_size=3, stride=1, padding=1, dilation=1)

    ms_out, ms_grad = _run_unfold_forward_backward(ms_x, forward_fn, mode)

    # Zero tolerance check (or very low tolerance)
    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_unfold_bf16(mode):
    """
    Feature: bf16 dtype support for mint.nn.functional.unfold.
    Description: Test Unfold with bf16 dtype.
    Expectation: Results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((2, 3, 8, 8), np.float32)

    ms_bf16 = ms.bfloat16
    torch_bf16 = torch.bfloat16

    # PyTorch reference
    torch_x = torch.tensor(x_np, dtype=torch_bf16)
    torch_out = F.unfold(torch_x, kernel_size=3)
    expect = torch_out.to(torch.float32).numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np, dtype=ms_bf16)

    def forward_fn(x):
        return mint.nn.functional.unfold(x, kernel_size=3)

    if mode == "pynative":
        ms_out = forward_fn(ms_x)
    else:
        ms_out = jit(forward_fn, backend="ms_backend", jit_level="O0")(ms_x)

    ms_out_f32 = ms_out.astype(ms.float32)

    allclose_nparray(expect, ms_out_f32.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_unfold_single_channel(mode):
    """
    Feature: Single channel input for mint.nn.functional.unfold.
    Description: Test Unfold with single channel input.
    Expectation: Results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((1, 1, 6, 6), np.float32)

    # PyTorch reference
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_out = F.unfold(torch_x, kernel_size=2)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)

    def forward_fn(x):
        return mint.nn.functional.unfold(x, kernel_size=2)

    ms_out, ms_grad = _run_unfold_forward_backward(ms_x, forward_fn, mode)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)
