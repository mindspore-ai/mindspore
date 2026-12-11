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
""" mint.nn.ConvTranspose2d operator test cases """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch
from torch import nn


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


def create_ms_conv_transpose2d(in_channels, out_channels, kernel_size, stride=1, padding=0,
                               output_padding=0, groups=1, bias=True, dilation=1, dtype=ms.float32):
    """Create MindSpore ConvTranspose2d module with specified weights."""
    conv = mint.nn.ConvTranspose2d(
        in_channels, out_channels, kernel_size,
        stride=stride, padding=padding, output_padding=output_padding,
        groups=groups, bias=bias, dilation=dilation, dtype=dtype
    )
    return conv


def create_torch_conv_transpose2d(in_channels, out_channels, kernel_size, stride=1, padding=0,
                                  output_padding=0, groups=1, bias=True, dilation=1, dtype=torch.float32):
    """Create PyTorch ConvTranspose2d module."""
    conv = nn.ConvTranspose2d(
        in_channels, out_channels, kernel_size,
        stride=stride, padding=padding, output_padding=output_padding,
        groups=groups, bias=bias, dilation=dilation, dtype=dtype
    )
    return conv


def sync_weights(ms_conv, torch_conv):
    """Synchronize weights between MindSpore and PyTorch conv modules."""
    weight_np = torch_conv.weight.detach().numpy()
    ms_conv.weight = ms.Parameter(ms.Tensor(weight_np), name='weight')
    if torch_conv.bias is not None:
        bias_np = torch_conv.bias.detach().numpy()
        ms_conv.bias = ms.Parameter(ms.Tensor(bias_np), name='bias')


def torch_forward_and_grad(torch_conv, x_np, dtype_torch):
    """Run torch forward and input-gradient with sum-reduction."""
    torch_x = torch.tensor(x_np, dtype=dtype_torch, requires_grad=True)
    torch_out = torch_conv(torch_x)
    torch_out.sum().backward()
    return torch_out.detach().numpy(), torch_x.grad.detach().numpy()


def ms_forward_and_grad(ms_conv, x_np, mode):
    """Run MindSpore forward and input-gradient with sum-reduction."""
    ms_x = ms.Tensor(x_np)

    def forward_sum(x):
        return ms_conv(x).sum()

    if mode == "pynative":
        ms_out = ms_conv(ms_x)
        grad_fn = ops.grad(forward_sum, (0,))
        ms_grad = grad_fn(ms_x)
    else:
        ms_out = jit(ms_conv, backend="ms_backend", jit_level="O0")(ms_x)
        grad_fn = jit(ops.grad(forward_sum, (0,)), backend="ms_backend", jit_level="O0")
        ms_grad = grad_fn(ms_x)
    return ms_out.asnumpy(), ms_grad.asnumpy()


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_conv_transpose2d_std(mode):
    """
    Feature: standard forward and backward features for mint.nn.ConvTranspose2d.
    Description: test ConvTranspose2d module with basic configuration.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)

    # Setup
    batch, in_ch, out_ch = 2, 4, 3
    kernel_size = 3
    h, w = 8, 8
    dtype_np = np.float32
    dtype_torch = torch.float32
    dtype_ms = ms.float32

    # Create input
    x_np = generate_random_input((batch, in_ch, h, w), dtype_np)

    # Create PyTorch conv and get expected output
    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size, dtype=dtype_torch)
    torch_x = torch.tensor(x_np, dtype=dtype_torch, requires_grad=True)
    torch_out = torch_conv(torch_x)
    torch_out.backward(torch.ones_like(torch_out))
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.numpy()

    # Create MindSpore conv with same weights
    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size, dtype=dtype_ms)
    sync_weights(ms_conv, torch_conv)

    # Forward
    ms_x = ms.Tensor(x_np)
    if mode == "pynative":
        ms_out = ms_conv(ms_x)
    else:
        ms_out = jit(ms_conv, backend="ms_backend", jit_level="O0")(ms_x)

    # Backward
    def forward_fn(x):
        return ms_conv(x)

    if mode == "pynative":
        grad_fn = ops.grad(forward_fn, (0,))
        ms_grad = grad_fn(ms_x)
    else:
        grad_fn = jit(ops.grad(forward_fn, (0,)), backend="ms_backend", jit_level="O0")
        ms_grad = grad_fn(ms_x)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32])
def test_nn_conv_transpose2d_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for mint.nn.ConvTranspose2d.
    Description: test ConvTranspose2d with float32 dtype.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)

    batch, in_ch, out_ch = 2, 2, 3
    kernel_size = 2
    h, w = 4, 4

    dtype_map = {
        np.float32: (torch.float32, ms.float32),
    }
    dtype_torch, dtype_ms = dtype_map[dtype]

    x_np = generate_random_input((batch, in_ch, h, w), dtype)
    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size, dtype=dtype_torch)
    expect, expect_grad = torch_forward_and_grad(torch_conv, x_np, dtype_torch)

    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size, dtype=dtype_ms)
    sync_weights(ms_conv, torch_conv)

    ms_out, ms_grad = ms_forward_and_grad(ms_conv, x_np, mode)

    allclose_nparray(expect, ms_out, rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("stride", [1, 2, (1, 2)])
def test_nn_conv_transpose2d_stride(mode, stride):
    """
    Feature: stride parameter coverage for mint.nn.ConvTranspose2d.
    Description: test ConvTranspose2d with various stride values.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)

    batch, in_ch, out_ch = 1, 2, 2
    kernel_size = 2
    h, w = 4, 4

    x_np = generate_random_input((batch, in_ch, h, w), np.float32)
    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size, stride=stride)
    expect, expect_grad = torch_forward_and_grad(torch_conv, x_np, torch.float32)

    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size, stride=stride)
    sync_weights(ms_conv, torch_conv)

    ms_out, ms_grad = ms_forward_and_grad(ms_conv, x_np, mode)

    allclose_nparray(expect, ms_out, rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("padding", [0, 1, 2, (1, 2)])
def test_nn_conv_transpose2d_padding(mode, padding):
    """
    Feature: padding parameter coverage for mint.nn.ConvTranspose2d.
    Description: test ConvTranspose2d with various padding values.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)

    batch, in_ch, out_ch = 1, 2, 2
    kernel_size = 3
    h, w = 6, 6

    x_np = generate_random_input((batch, in_ch, h, w), np.float32)
    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size, padding=padding)
    expect, expect_grad = torch_forward_and_grad(torch_conv, x_np, torch.float32)

    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size, padding=padding)
    sync_weights(ms_conv, torch_conv)

    ms_out, ms_grad = ms_forward_and_grad(ms_conv, x_np, mode)

    allclose_nparray(expect, ms_out, rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("output_padding", [0, 1])
def test_nn_conv_transpose2d_output_padding(mode, output_padding):
    """
    Feature: output_padding parameter coverage for mint.nn.ConvTranspose2d.
    Description: test ConvTranspose2d with various output_padding values.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)

    batch, in_ch, out_ch = 1, 2, 2
    kernel_size = 3
    stride = 2  # output_padding requires stride > 1
    h, w = 4, 4

    x_np = generate_random_input((batch, in_ch, h, w), np.float32)
    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size, stride=stride,
                                               output_padding=output_padding)
    expect, expect_grad = torch_forward_and_grad(torch_conv, x_np, torch.float32)

    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size, stride=stride,
                                         output_padding=output_padding)
    sync_weights(ms_conv, torch_conv)

    ms_out, ms_grad = ms_forward_and_grad(ms_conv, x_np, mode)

    allclose_nparray(expect, ms_out, rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dilation", [1, 2])
def test_nn_conv_transpose2d_dilation(mode, dilation):
    """
    Feature: dilation parameter coverage for mint.nn.ConvTranspose2d.
    Description: test ConvTranspose2d with various dilation values.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)

    batch, in_ch, out_ch = 1, 2, 2
    kernel_size = 2
    h, w = 8, 8

    x_np = generate_random_input((batch, in_ch, h, w), np.float32)
    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size, dilation=dilation)
    expect, expect_grad = torch_forward_and_grad(torch_conv, x_np, torch.float32)

    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size, dilation=dilation)
    sync_weights(ms_conv, torch_conv)

    ms_out, ms_grad = ms_forward_and_grad(ms_conv, x_np, mode)

    allclose_nparray(expect, ms_out, rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("groups", [1, 2])
def test_nn_conv_transpose2d_groups(mode, groups):
    """
    Feature: groups parameter coverage for mint.nn.ConvTranspose2d.
    Description: test ConvTranspose2d with various groups values.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)

    batch, in_ch, out_ch = 1, 4, 4
    kernel_size = 2
    h, w = 6, 6

    x_np = generate_random_input((batch, in_ch, h, w), np.float32)
    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size, groups=groups)
    expect, expect_grad = torch_forward_and_grad(torch_conv, x_np, torch.float32)

    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size, groups=groups)
    sync_weights(ms_conv, torch_conv)

    ms_out, ms_grad = ms_forward_and_grad(ms_conv, x_np, mode)

    allclose_nparray(expect, ms_out, rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("use_bias", [True, False])
def test_nn_conv_transpose2d_bias(mode, use_bias):
    """
    Feature: bias parameter coverage for mint.nn.ConvTranspose2d.
    Description: test ConvTranspose2d with and without bias.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)

    batch, in_ch, out_ch = 1, 2, 3
    kernel_size = 2
    h, w = 4, 4

    x_np = generate_random_input((batch, in_ch, h, w), np.float32)
    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size, bias=use_bias)
    expect, expect_grad = torch_forward_and_grad(torch_conv, x_np, torch.float32)

    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size, bias=use_bias)
    sync_weights(ms_conv, torch_conv)

    ms_out, ms_grad = ms_forward_and_grad(ms_conv, x_np, mode)

    allclose_nparray(expect, ms_out, rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_conv_transpose2d_inf_nan(mode):
    """
    Feature: inf/nan handling for mint.nn.ConvTranspose2d.
    Description: test ConvTranspose2d with inf and nan values.
    Expectation: NaN propagation matches PyTorch behavior.
    """
    _set_mode(mode)

    batch, in_ch, out_ch = 1, 2, 2
    kernel_size = 2
    h, w = 4, 4

    # Create input with special values
    x_np = generate_random_input((batch, in_ch, h, w), np.float32)
    x_np[0, 0, 0, 0] = np.inf
    x_np[0, 0, 1, 1] = np.nan
    x_np[0, 1, 2, 2] = -np.inf

    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size)
    expect, expect_grad = torch_forward_and_grad(torch_conv, x_np, torch.float32)

    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size)
    sync_weights(ms_conv, torch_conv)

    ms_out, ms_grad = ms_forward_and_grad(ms_conv, x_np, mode)

    allclose_nparray(expect, ms_out, rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, ms_grad, rtol=0, atol=0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_conv_transpose2d_non_contiguous(mode):
    """
    Feature: non-contiguous tensor support for mint.nn.ConvTranspose2d.
    Description: test ConvTranspose2d with non-contiguous input.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)

    batch, in_ch, out_ch = 2, 3, 4
    kernel_size = 2
    h, w = 6, 6

    # Create base input and transpose to make non-contiguous
    # Use transpose(0, 1) to create non-contiguous tensor (swap batch and channel dims)
    x_np = generate_random_input((in_ch, batch, h, w), np.float32)

    # PyTorch non-contiguous forward
    pt_x_base = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    pt_x = pt_x_base.transpose(0, 1)  # (in_ch, batch, h, w) -> (batch, in_ch, h, w)
    assert not pt_x.is_contiguous()

    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size)
    torch_out = torch_conv(pt_x)
    expect = torch_out.detach().numpy()

    # PyTorch backward
    torch_out.sum().backward()
    expect_grad = pt_x_base.grad.detach().numpy()

    # MindSpore non-contiguous
    ms_x_base = ms.Tensor(x_np)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size)
    sync_weights(ms_conv, torch_conv)

    def forward_sum(x):
        return ms_conv(mint.transpose(x, 0, 1)).sum()

    if mode == "pynative":
        ms_out = ms_conv(ms_x)
        grad_fn = ops.grad(forward_sum, (0,))
        ms_grad = grad_fn(ms_x_base)
    else:
        ms_out = jit(ms_conv, backend="ms_backend", jit_level="O0")(ms_x)
        grad_fn = jit(ops.grad(forward_sum, (0,)), backend="ms_backend", jit_level="O0")
        ms_grad = grad_fn(ms_x_base)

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
def test_nn_conv_transpose2d_vmap(mode, batch_size):
    """
    Feature: vmap support for mint.nn.ConvTranspose2d.
    Description: test ConvTranspose2d with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)

    in_ch, out_ch = 2, 3
    kernel_size = 2
    h, w = 4, 4

    # Create batched input with extra dimension for vmap: (batch_size, 1, C, H, W)
    # vmap on axis=0 will give each sample (1, C, H, W) which is 4D for conv_transpose2d
    # Generate each batch sample in different value ranges to avoid numerical issues
    x_np = np.zeros((batch_size, 1, in_ch, h, w), dtype=np.float32)
    for i in range(batch_size):
        low = -1 + i * 0.1
        high = low + 1
        x_np[i] = np.random.uniform(low, high, (1, in_ch, h, w)).astype(np.float32)

    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size)
    torch_x = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)

    def torch_conv_fn(x):
        return torch_conv(x)

    pt_vmap = torch.vmap(torch_conv_fn, in_dims=0)
    torch_out = pt_vmap(torch_x)
    torch_out.sum().backward()
    expect = torch_out.detach().numpy()
    expect_grad = torch_x.grad.numpy()

    # MindSpore with vmap
    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size)
    sync_weights(ms_conv, torch_conv)

    def conv_func(x):
        return ms_conv(x)

    vmap_conv = vmap(conv_func, in_axes=0)
    ms_x = ms.Tensor(x_np, dtype=ms.float32)

    if mode == "KBK":
        vmap_conv = jit(vmap_conv, backend="ms_backend", jit_level="O0")

    ms_out = vmap_conv(ms_x)

    def forward_sum(x):
        return vmap_conv(x).sum()

    if mode == "pynative":
        grad_fn = ops.grad(forward_sum, (0,))
        ms_grad = grad_fn(ms_x)
    else:
        grad_fn = jit(ops.grad(forward_sum, (0,)), backend="ms_backend", jit_level="O0")
        ms_grad = grad_fn(ms_x)

    allclose_nparray(expect, ms_out.asnumpy(), rtol=1e-6, atol=1e-6)
    allclose_nparray(expect_grad, ms_grad.asnumpy(), rtol=1e-6, atol=1e-6)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_conv_transpose2d_backward_comprehensive(mode):
    """
    Feature: comprehensive backward test for mint.nn.ConvTranspose2d.
    Description: test backward for input, weight, and bias gradients.
    Expectation: all gradients match PyTorch implementation.
    """
    _set_mode(mode)

    batch, in_ch, out_ch = 2, 3, 4
    kernel_size = 3
    h, w = 6, 6

    x_np = generate_random_input((batch, in_ch, h, w), np.float32)

    # PyTorch backward
    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size, bias=True)
    torch_x = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    torch_conv.weight.requires_grad_(True)
    torch_conv.bias.requires_grad_(True)

    torch_out = torch_conv(torch_x)
    loss = torch_out.sum()
    loss.backward()

    expect_x_grad = torch_x.grad.numpy()
    expect_w_grad = torch_conv.weight.grad.numpy()
    expect_b_grad = torch_conv.bias.grad.numpy()

    # MindSpore backward
    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size, bias=True)
    sync_weights(ms_conv, torch_conv)

    def forward_with_sum(x):
        out = ms_conv(x)
        return out.sum()

    ms_x = ms.Tensor(x_np)

    params = ms_conv.trainable_params()
    if mode == "pynative":
        grad_fn = ops.grad(forward_with_sum, grad_position=0, weights=params)
        ms_x_grad, ms_param_grads = grad_fn(ms_x)
    else:
        grad_fn = jit(ops.grad(forward_with_sum, grad_position=0, weights=params),
                      backend="ms_backend", jit_level="O0")
        ms_x_grad, ms_param_grads = grad_fn(ms_x)

    allclose_nparray(expect_x_grad, ms_x_grad.asnumpy(), rtol=0, atol=0)

    param_grad_map = {param.name: grad.asnumpy() for param, grad in zip(params, ms_param_grads)}
    allclose_nparray(expect_w_grad, param_grad_map["weight"], rtol=0, atol=0)
    allclose_nparray(expect_b_grad, param_grad_map["bias"], rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_conv_transpose2d_empty_tensor(mode):
    """
    Feature: empty tensor support for mint.nn.ConvTranspose2d.
    Description: test ConvTranspose2d with empty batch dimension.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)

    batch, in_ch, out_ch = 0, 2, 3
    kernel_size = 3
    h, w = 8, 8

    x_np = generate_random_input((batch, in_ch, h, w), np.float32)
    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size)
    expect, expect_grad = torch_forward_and_grad(torch_conv, x_np, torch.float32)

    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size)
    sync_weights(ms_conv, torch_conv)

    ms_out, ms_grad = ms_forward_and_grad(ms_conv, x_np, mode)

    allclose_nparray(expect, ms_out, rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
def test_nn_conv_transpose2d_dynamic_shape():
    """
    Feature: dynamic shape support for mint.nn.ConvTranspose2d.
    Description: test ConvTranspose2d with dynamic batch dimension in GRAPH_MODE.
    Expectation: results match PyTorch implementation for each shape.
    """
    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    class ConvTranspose2dNet(ms.nn.Cell):
        """Network for dynamic shape ConvTranspose2d."""
        def __init__(self):
            super().__init__()
            self.conv = create_ms_conv_transpose2d(2, 3, 3, dtype=ms.float32)

        def construct(self, x):
            """Forward function."""
            return self.conv(x)

    net = ConvTranspose2dNet()
    x_dyn = ms.Tensor(shape=[None, 2, 8, 8], dtype=ms.float32)
    net.set_inputs(x_dyn)

    torch_conv = create_torch_conv_transpose2d(2, 3, 3, dtype=torch.float32)
    sync_weights(net.conv, torch_conv)

    for batch in [1, 2, 4]:
        x_np = generate_random_input((batch, 2, 8, 8), np.float32)
        torch_out, torch_grad = torch_forward_and_grad(torch_conv, x_np, torch.float32)
        ms_x = ms.Tensor(x_np)
        ms_out = net(ms_x)

        def forward_sum(x):
            return net(x).sum()

        grad_fn = jit(ops.grad(forward_sum, (0,)), backend="ms_backend", jit_level="O0")
        ms_grad = grad_fn(ms_x)

        allclose_nparray(torch_out, ms_out.asnumpy(), rtol=0, atol=0)
        allclose_nparray(torch_grad, ms_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_conv_transpose2d_input_range(mode):
    """
    Feature: input range validation for mint.nn.ConvTranspose2d.
    Description: test ConvTranspose2d with extremely large and small values.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)

    batch, in_ch, out_ch = 1, 2, 2
    kernel_size = 3
    h, w = 8, 8

    x_large = np.full((batch, in_ch, h, w), 1e5, dtype=np.float32)
    x_small = np.full((batch, in_ch, h, w), 1e-5, dtype=np.float32)

    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size)

    expect_large, expect_grad_large = torch_forward_and_grad(torch_conv, x_large, torch.float32)
    expect_small, expect_grad_small = torch_forward_and_grad(torch_conv, x_small, torch.float32)

    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size)
    sync_weights(ms_conv, torch_conv)

    ms_out_large, ms_grad_large = ms_forward_and_grad(ms_conv, x_large, mode)
    ms_out_small, ms_grad_small = ms_forward_and_grad(ms_conv, x_small, mode)

    allclose_nparray(expect_large, ms_out_large, rtol=0, atol=0)
    allclose_nparray(expect_grad_large, ms_grad_large, rtol=0, atol=0)
    allclose_nparray(expect_small, ms_out_small, rtol=0, atol=0)
    allclose_nparray(expect_grad_small, ms_grad_small, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("kernel_size", [1, 2, 3, (2, 3), (3, 2)])
def test_nn_conv_transpose2d_kernel_size(mode, kernel_size):
    """
    Feature: kernel_size parameter coverage for mint.nn.ConvTranspose2d.
    Description: test ConvTranspose2d with various kernel sizes.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)

    batch, in_ch, out_ch = 1, 2, 2
    h, w = 8, 8

    x_np = generate_random_input((batch, in_ch, h, w), np.float32)
    torch_conv = create_torch_conv_transpose2d(in_ch, out_ch, kernel_size)
    expect, expect_grad = torch_forward_and_grad(torch_conv, x_np, torch.float32)

    ms_conv = create_ms_conv_transpose2d(in_ch, out_ch, kernel_size)
    sync_weights(ms_conv, torch_conv)

    ms_out, ms_grad = ms_forward_and_grad(ms_conv, x_np, mode)

    allclose_nparray(expect, ms_out, rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("padding", [0, (1, 0)])
def test_nn_conv_transpose2d_complex_config(mode, padding):
    """
    Feature: complex configuration for mint.nn.ConvTranspose2d.
    Description: test ConvTranspose2d with multiple parameters combined.
    Expectation: results match PyTorch implementation.
    """
    _set_mode(mode)

    batch, in_ch, out_ch = 2, 6, 8
    kernel_size = (3, 2)
    stride = (2, 1)
    output_padding = (1, 0)
    dilation = (1, 1)  # Note: output_padding requires dilation=1
    groups = 2
    h, w = 8, 12

    x_np = generate_random_input((batch, in_ch, h, w), np.float32)
    torch_conv = create_torch_conv_transpose2d(
        in_ch, out_ch, kernel_size,
        stride=stride, padding=padding, output_padding=output_padding,
        dilation=dilation, groups=groups
    )
    expect, expect_grad = torch_forward_and_grad(torch_conv, x_np, torch.float32)

    ms_conv = create_ms_conv_transpose2d(
        in_ch, out_ch, kernel_size,
        stride=stride, padding=padding, output_padding=output_padding,
        dilation=dilation, groups=groups
    )
    sync_weights(ms_conv, torch_conv)

    ms_out, ms_grad = ms_forward_and_grad(ms_conv, x_np, mode)

    allclose_nparray(expect, ms_out, rtol=0, atol=0)
    allclose_nparray(expect_grad, ms_grad, rtol=0, atol=0)
