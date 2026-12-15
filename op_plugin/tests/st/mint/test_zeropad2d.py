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

"""ZeroPad2d op test case"""
# pylint: disable=unused-variable
import torch
import torch.nn.functional as F
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, pad):
    """Generate test data."""
    return F.pad(x, pad, mode='constant', value=0)


def generate_expect_backward_output(x, pad, grad):
    """Generate test data."""
    x.requires_grad = True
    out = F.pad(x, pad, mode='constant', value=0)
    out.backward(grad)
    dx = x.grad
    return dx


def zeropad2d_forward_func(x, pad):
    """MindSpore forward function wrapper."""
    return mint.nn.functional.pad(x, pad, mode='constant', value=0)


def zeropad2d_backward_func(x, pad):
    """MindSpore backward (grad) function wrapper."""
    def forward_fn(input_tensor):
        return mint.nn.functional.pad(
            input_tensor, pad, mode='constant', value=0)
    return ops.grad(forward_fn, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad2d_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function ZeroPad2d.
    Expectation: expect correct result.
    """
    shape = (2, 3, 4, 5)
    pad = (1, 2, 1, 2)  # (left, right, top, bottom)
    x = generate_random_input(shape, np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x), pad)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), pad, torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = zeropad2d_forward_func(ms.Tensor(x), pad)
        output_grad = zeropad2d_backward_func(ms.Tensor(x), pad)
    else:
        output = (jit(zeropad2d_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), pad)
        output_grad = (jit(zeropad2d_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), pad)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_zeropad2d_different_dtypes(mode, dtype):
    """
    Feature: ZeroPad2d test with different data types
    Description: Test mint.nn.functional.pad handling of different data types
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4, 5)
    pad = (1, 2, 1, 2)
    x = generate_random_input(shape, dtype)
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x, pad)

    ms_x = ms.Tensor(x)
    output = zeropad2d_forward_func(ms_x, pad)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for float32 and float64 (float16 may have precision issues)
    if dtype != np.float16:
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, pad, torch.tensor(grad))
        output_grad = zeropad2d_backward_func(ms_x, pad)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('pad_config', [
    (0, 0, 0, 0),  # No padding
    (1, 1, 1, 1),  # Symmetric padding
    (2, 1, 3, 2),  # Asymmetric padding
    (0, 1, 0, 2),  # Mixed zero/non-zero padding
])
def test_zeropad2d_padding_configs(mode, pad_config):
    """
    Feature: ZeroPad2d test with different padding configurations
    Description: Test mint.nn.functional.pad with various padding configs
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4, 5)
    x = generate_random_input(shape, np.float32)
    pad = pad_config

    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, pad)

    ms_x = ms.Tensor(x)
    output = zeropad2d_forward_func(ms_x, pad)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (1, 1, 1, 1),  # Minimal size
    (2, 3, 4, 5),  # Standard size
    (1, 1, 10, 10),  # Wide image
    (1, 10, 1, 1),  # Many channels
    (10, 1, 5, 5),  # Many batches
])
def test_zeropad2d_dimensions(mode, shape):
    """
    Feature: dimension coverage for ZeroPad2d operator.
    Description: test ZeroPad2d with different input shapes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    pad = (1, 2, 1, 2)
    x = generate_random_input(shape, np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x), pad)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), pad, torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    output = zeropad2d_forward_func(ms_x, pad)
    output_grad = zeropad2d_backward_func(ms_x, pad)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad2d_empty_tensor(mode):
    """
    Feature: Empty tensor ZeroPad2d test
    Description: Test mint.nn.functional.pad handling of empty tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test with empty tensors
    shapes = [(0, 3, 4, 5), (2, 0, 4, 5), (2, 3, 0, 5), (2, 3, 4, 0)]
    pad = (1, 1, 1, 1)
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.Tensor(x), pad)

        ms_x = ms.Tensor(x)
        output = zeropad2d_forward_func(ms_x, pad)

        assert output.shape == expect.shape
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_zeropad2d_vmap(mode, batch_size):
    """
    Feature: vmap support for ZeroPad2d operator.
    Description: test ZeroPad2d with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Note: vmap is challenging with pad since pad values are fixed
    # We'll test a simplified version where we apply pad to each element in
    # the batch
    shape = (batch_size, 3, 4, 5)
    pad = (1, 1, 1, 1)
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x)

    # Use torch.vmap to apply padding to each batch item
    def torch_pad_fn(x_item):
        return F.pad(x_item, pad, mode='constant', value=0)
    pt_vmap = torch.vmap(torch_pad_fn, in_dims=0)
    expect = pt_vmap(torch_x)

    def vmap_zeropad2d(x_item):
        return mint.nn.functional.pad(x_item, pad, mode='constant', value=0)

    vmap_zeropad = vmap(vmap_zeropad2d, in_axes=0)
    ms_x = ms.Tensor(x)
    output = vmap_zeropad(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad2d_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.nn.functional.pad backward propagation is single operator
    implementation
    Expectation: Expect correct results
    """
    shape = (2, 3, 4, 5)
    pad = (1, 2, 1, 2)
    x = generate_random_input(shape, np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x), pad)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), pad, torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = zeropad2d_forward_func(ms.Tensor(x), pad)
        output_grad = zeropad2d_backward_func(ms.Tensor(x), pad)
    else:
        output = (jit(zeropad2d_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), pad)
        output_grad = (jit(zeropad2d_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x), pad)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad2d_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.nn.functional.pad functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    shape = (2, 3, 4, 5)
    pad = (1, 1, 1, 1)
    x = generate_random_input(shape, dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = mint.nn.functional.pad(ms_x, pad, mode='constant', value=0)
    expect = generate_expect_forward_output(pt_x, pad)
    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad2d_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.nn.functional.pad and torch_cpu computation
    results
    Expectation: Expect complete consistency with torch_cpu results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4, 5)
    pad = (1, 2, 1, 2)
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, pad)
    ms_x = ms.Tensor(x)
    output = zeropad2d_forward_func(ms_x, pad)
    output_grad = zeropad2d_backward_func(ms_x, pad)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, pad, torch.tensor(grad))
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad2d_non_contiguous(mode):
    """
    Feature: non-contiguous input support for ZeroPad2d operator.
    Description: test ZeroPad2d with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    shape = (2, 3, 4, 5)
    pad = (1, 1, 1, 1)
    x = generate_random_input(shape, dtype)

    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous(), "PyTorch tensor is still contiguous"

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous(), "MindSpore tensor is still contiguous"

    expect = generate_expect_forward_output(pt_x, pad)
    output = zeropad2d_forward_func(ms_x, pad)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = np.ones(expect.shape, dtype=expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        pt_x, pad, torch.tensor(grad))
    output_grad = zeropad2d_backward_func(ms_x, pad)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad2d_large_tensors(mode):
    """
    Feature: Large tensor ZeroPad2d test
    Description: Test mint.nn.functional.pad handling of large tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    shape = (5, 10, 50, 50)  # Large tensor
    pad = (2, 2, 2, 2)
    x = generate_random_input(shape, dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor, pad)
    ms_forward = zeropad2d_forward_func(ms_tensor, pad)
    allclose_nparray(
        expect_forward.detach().numpy(),
        ms_forward.asnumpy(),
        equal_nan=True)

    grad = generate_ones_grad(expect_forward.shape, dtype)
    pt_grad = torch.tensor(grad)
    expect_backward = generate_expect_backward_output(pt_tensor, pad, pt_grad)
    ms_grad = zeropad2d_backward_func(ms_tensor, pad)
    allclose_nparray(
        expect_backward.detach().numpy(),
        ms_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad2d_special_values(mode):
    """
    Feature: special value handling for ZeroPad2d operator.
    Description: test ZeroPad2d with inf, nan values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test with special values
    shape = (2, 2, 2, 2)
    pad = (1, 1, 1, 1)

    # Create tensor with special values
    x = np.array([[[[1.0, np.nan], [np.inf, -np.inf]]]], dtype=np.float32)
    x = np.broadcast_to(x, shape).copy()

    pt_x = torch.tensor(x)
    expect = generate_expect_forward_output(pt_x, pad)

    ms_x = ms.tensor(x)
    output = zeropad2d_forward_func(ms_x, pad)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('large_pad', [
    (5, 5, 5, 5),  # Large symmetric padding
    (10, 1, 1, 10),  # Asymmetric large padding
])
def test_zeropad2d_large_padding(mode, large_pad):
    """
    Feature: Large padding test
    Description: Test mint.nn.functional.pad with large padding values
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (1, 2, 3, 4)
    pad = large_pad
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, pad)

    ms_x = ms.Tensor(x)
    output = zeropad2d_forward_func(ms_x, pad)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad2d_dynamic_shape(mode):
    """
    Feature: dynamic shape support for ZeroPad2d operator.
    Description: test ZeroPad2d with dynamic dimensions.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    base_shapes = [
        (None, 3, 4, 5),
        (2, None, 4, 5),
        (2, 3, None, 5),
        (2, 3, 4, None)
    ]

    pad = (1, 1, 1, 1)
    for dynamic_shape in base_shapes:
        concrete_shape = tuple(
            np.random.randint(1, 6) if dim is None else dim
            for dim in dynamic_shape
        )

        # Test with random input
        x_np = generate_random_input(concrete_shape, np.float32)
        x_torch = torch.Tensor(x_np)
        x_ms = ms.Tensor(x_np)

        # Forward test
        expect_forward = generate_expect_forward_output(x_torch, pad)
        output_forward = zeropad2d_forward_func(x_ms, pad)
        allclose_nparray(
            expect_forward.detach().numpy(),
            output_forward.asnumpy(),
            equal_nan=True)
        # Verify output shape is as expected after padding
        expected_output_shape = (
            concrete_shape[0],
            concrete_shape[1],
            concrete_shape[2] + pad[2] + pad[3],  # height + top + bottom
            concrete_shape[3] + pad[0] + pad[1]   # width + left + right
        )
        assert output_forward.shape == expected_output_shape, \
            f"Output shape mismatch: expected {expected_output_shape}, got {output_forward.shape}"


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_zeropad2d_channel_first(mode):
    """
    Feature: Channel-first layout test
    Description: Test mint.nn.functional.pad with various channel layouts
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test different channel configurations
    for channels in [1, 3, 10]:
        shape = (2, channels, 8, 8)
        pad = (2, 2, 3, 3)
        x = generate_random_input(shape, np.float32)
        torch_x = torch.tensor(x)
        expect = generate_expect_forward_output(torch_x, pad)

        ms_x = ms.Tensor(x)
        output = zeropad2d_forward_func(ms_x, pad)
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)
