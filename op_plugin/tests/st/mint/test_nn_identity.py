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
""" mint.nn.Identity operator test cases """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, jit, vmap, ops
import torch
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


def _identity_forward(identity_layer, ms_x, mode):
    """Forward pass helper."""
    if mode == "pynative":
        return identity_layer(ms_x)
    return jit(identity_layer, backend="ms_backend", jit_level="O0")(ms_x)


def _identity_grad(identity_layer, ms_x, mode):
    """Backward pass helper."""
    def forward_sum(x):
        return identity_layer(x).sum()

    grad_fn = ops.grad(forward_sum, (0,))
    if mode == "KBK":
        grad_fn = jit(grad_fn, backend="ms_backend", jit_level="O0")
    return grad_fn(ms_x)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_identity_std(mode):
    """
    Feature: Standard forward and backward features for mint.nn.Identity.
    Description: Test standard forward and backward functionality.
    Expectation: Output equals input; gradient equals ones.
    """
    _set_mode(mode)
    x_np = generate_random_input((2, 3, 4), np.float32)

    # PyTorch reference
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_identity = torch.nn.Identity()
    torch_out = torch_identity(torch_x)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)
    identity_layer = mint.nn.Identity()

    ms_out = _identity_forward(identity_layer, ms_x, mode)
    ms_grad = _identity_grad(identity_layer, ms_x, mode)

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
def test_nn_identity_dtype_coverage(mode, dtype):
    """
    Feature: Data type coverage test for mint.nn.Identity.
    Description: Test identity with various data types.
    Expectation: Results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((3, 3), dtype)

    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x_np, dtype=torch_dtype_map.get(dtype, torch.float32))
    torch_identity = torch.nn.Identity()
    expect = torch_identity(torch_x).numpy()

    ms_x = ms.Tensor(x_np)
    identity_layer = mint.nn.Identity()
    ms_out = _identity_forward(identity_layer, ms_x, mode)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)

    # Backward test
    torch_x_grad = torch.tensor(x_np, dtype=torch_dtype_map.get(dtype, torch.float32), requires_grad=True)
    torch_out_grad = torch_identity(torch_x_grad)
    torch_out_grad.sum().backward()
    expect_grad = torch_x_grad.grad.numpy()

    ms_grad = _identity_grad(identity_layer, ms_x, mode)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(0,), (0, 3), (2, 0, 3)])
def test_nn_identity_empty_tensor(mode, shape):
    """
    Feature: Empty tensor support for mint.nn.Identity.
    Description: Test identity with empty tensors.
    Expectation: Output shape matches input; no errors.
    """
    _set_mode(mode)
    x_np = generate_random_input(shape, np.float32)

    # PyTorch reference
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_identity = torch.nn.Identity()
    torch_out = torch_identity(torch_x)
    expect = torch_out.detach().numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)
    identity_layer = mint.nn.Identity()

    ms_out = _identity_forward(identity_layer, ms_x, mode)
    ms_grad = _identity_grad(identity_layer, ms_x, mode)

    assert ms_out.shape == x_np.shape
    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(np.ones_like(x_np), ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_identity_inf_nan(mode):
    """
    Feature: Inf/NaN input support for mint.nn.Identity.
    Description: Test identity with inf and nan values.
    Expectation: Output preserves inf/nan; gradient is ones.
    """
    _set_mode(mode)
    x_np = np.array([np.inf, -np.inf, np.nan, 2.0, -1.5], dtype=np.float32)

    # PyTorch reference
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_identity = torch.nn.Identity()
    torch_out = torch_identity(torch_x)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)
    identity_layer = mint.nn.Identity()

    ms_out = _identity_forward(identity_layer, ms_x, mode)
    ms_grad = _identity_grad(identity_layer, ms_x, mode)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_identity_non_contiguous(mode):
    """
    Feature: Non-contiguous input support for mint.nn.Identity.
    Description: Test identity with transposed (non-contiguous) input.
    Expectation: Output matches transposed input; gradient is ones.
    """
    _set_mode(mode)
    x_np = generate_random_input((2, 3, 4), np.float32)
    x_np_t = np.swapaxes(x_np, 1, 2)

    # PyTorch reference
    torch_x_base = torch.tensor(x_np)
    torch_x = torch_x_base.transpose(1, 2)
    torch_x.requires_grad = True
    torch_identity = torch.nn.Identity()
    torch_out = torch_identity(torch_x)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np).transpose(1, 2)
    identity_layer = mint.nn.Identity()

    ms_out = _identity_forward(identity_layer, ms_x, mode)
    ms_grad = _identity_grad(identity_layer, ms_x, mode)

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
def test_nn_identity_vmap(mode, batch_size):
    """
    Feature: vmap support for mint.nn.Identity.
    Description: Validate output shape with vmap over batch.
    Expectation: Output equals input for all batch elements.
    """
    _set_mode(mode)
    x_np = generate_random_input((batch_size, 3, 4), np.float32)

    # PyTorch reference
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_identity = torch.nn.Identity()
    torch_out = torch_identity(torch_x)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)
    identity_layer = mint.nn.Identity()

    def identity_single(x):
        return identity_layer(x)

    vmap_identity = vmap(identity_single, in_axes=0)
    if mode == "KBK":
        vmap_identity = jit(vmap_identity, backend="ms_backend", jit_level="O0")
    ms_out = vmap_identity(ms_x)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)

    # Backward test
    def forward_sum(x):
        return vmap_identity(x).sum()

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
def test_nn_identity_dynamic_shape():
    """
    Feature: Dynamic shape support for mint.nn.Identity.
    Description: Validate output shape in GRAPH_MODE with dynamic shapes.
    Expectation: Output shape matches input shape.
    """
    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    class IdentityNet(ms.nn.Cell):
        """Network for dynamic shape identity."""
        def __init__(self):
            super().__init__()
            self.identity = mint.nn.Identity()

        def construct(self, x):
            """Forward function."""
            return self.identity(x)

    net = IdentityNet()
    x_dyn = ms.Tensor(shape=[None, None, None], dtype=ms.float32)
    net.set_inputs(x_dyn)

    def forward_sum(x):
        return net(x).sum()

    for shape in [(16, 16, 4), (32, 8, 5), (8, 32, 10)]:
        x_np = generate_random_input(shape, np.float32)
        ms_x = ms.Tensor(x_np)
        ms_out = net(ms_x)

        assert ms_out.shape == tuple(shape)
        allclose_nparray(x_np, ms_out.asnumpy(), rtol=0, atol=0)

        grad_fn = ops.grad(forward_sum, (0,))
        ms_grad = grad_fn(ms_x)
        allclose_nparray(np.ones_like(x_np), ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_identity_input_unchanged(mode):
    """
    Feature: Identity should return input unchanged.
    Description: Verify identity layer returns exactly the input values.
    Expectation: Output is exactly equal to input.
    """
    _set_mode(mode)
    x_np = generate_random_input((5, 5), np.float32)

    # PyTorch reference
    torch_x = torch.tensor(x_np)
    torch_identity = torch.nn.Identity()
    torch_out = torch_identity(torch_x)
    expect = torch_out.numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)
    identity_layer = mint.nn.Identity()
    ms_out = _identity_forward(identity_layer, ms_x, mode)

    # Strict equality check
    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    # Also verify against original input
    allclose_nparray(x_np, ms_out.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_identity_gradient_passthrough(mode):
    """
    Feature: Identity gradient should pass through unchanged.
    Description: Verify backward gradient is all ones.
    Expectation: Gradient equals ones tensor.
    """
    _set_mode(mode)
    x_np = generate_random_input((4, 4, 4), np.float32)

    # MindSpore
    ms_x = ms.Tensor(x_np)
    identity_layer = mint.nn.Identity()
    ms_grad = _identity_grad(identity_layer, ms_x, mode)

    # Gradient should be all ones
    expect_grad = np.ones_like(x_np)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_identity_large_tensor(mode):
    """
    Feature: Large tensor handling test for mint.nn.Identity.
    Description: Test identity with large tensors.
    Expectation: Output equals input.
    """
    _set_mode(mode)
    x_np = generate_random_input((100, 100, 10), np.float32)

    # PyTorch reference
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_identity = torch.nn.Identity()
    torch_out = torch_identity(torch_x)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)
    identity_layer = mint.nn.Identity()

    ms_out = _identity_forward(identity_layer, ms_x, mode)
    ms_grad = _identity_grad(identity_layer, ms_x, mode)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_identity_input_range(mode):
    """
    Feature: Input range validation for mint.nn.Identity.
    Description: Test identity with large and small values.
    Expectation: Output equals input for all ranges.
    """
    _set_mode(mode)
    identity_layer = mint.nn.Identity()

    # Test large values
    x_large = np.full((2, 3), 1e10, dtype=np.float32)
    ms_x_large = ms.Tensor(x_large)
    ms_out_large = _identity_forward(identity_layer, ms_x_large, mode)
    allclose_nparray(x_large, ms_out_large.asnumpy(), rtol=0, atol=0)

    # Test small values
    x_small = np.full((2, 3), 1e-10, dtype=np.float32)
    ms_x_small = ms.Tensor(x_small)
    ms_out_small = _identity_forward(identity_layer, ms_x_small, mode)
    allclose_nparray(x_small, ms_out_small.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_identity_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu for mint.nn.Identity.
    Description: Test zero bias between mint.nn.Identity and torch_cpu results.
    Expectation: Complete consistency with torch_cpu results.
    """
    _set_mode(mode)
    x_np = generate_random_input((3, 4, 5), np.float32)

    # PyTorch reference
    torch_x = torch.tensor(x_np, requires_grad=True)
    torch_identity = torch.nn.Identity()
    torch_out = torch_identity(torch_x)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)
    identity_layer = mint.nn.Identity()

    ms_out = _identity_forward(identity_layer, ms_x, mode)
    ms_grad = _identity_grad(identity_layer, ms_x, mode)

    # Zero tolerance check
    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_nn_identity_integer_types(mode, dtype):
    """
    Feature: Integer type support for mint.nn.Identity.
    Description: Test identity with integer input types (forward only).
    Expectation: Results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = np.array([[1, 2, 3], [4, 5, 6]], dtype=dtype)

    # PyTorch reference
    torch_x = torch.tensor(x_np)
    torch_identity = torch.nn.Identity()
    torch_out = torch_identity(torch_x)
    expect = torch_out.numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np)
    identity_layer = mint.nn.Identity()
    ms_out = _identity_forward(identity_layer, ms_x, mode)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_identity_bf16(mode):
    """
    Feature: bf16 dtype support for mint.nn.Identity.
    Description: Test identity with bf16 dtype.
    Expectation: Results match PyTorch implementation.
    """
    _set_mode(mode)
    x_np = generate_random_input((3, 3), np.float32)

    ms_bf16 = ms.bfloat16
    torch_bf16 = torch.bfloat16

    # PyTorch reference
    torch_x = torch.tensor(x_np, dtype=torch_bf16)
    torch_identity = torch.nn.Identity()
    torch_out = torch_identity(torch_x)
    expect = torch_out.to(torch.float32).numpy()

    # MindSpore
    ms_x = ms.Tensor(x_np, dtype=ms_bf16)
    identity_layer = mint.nn.Identity()
    ms_out = _identity_forward(identity_layer, ms_x, mode)
    ms_out_f32 = ms_out.astype(ms.float32)

    allclose_nparray(expect, ms_out_f32.asnumpy(), rtol=0, atol=0)
