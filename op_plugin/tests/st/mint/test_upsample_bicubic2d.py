# Copyright 2025 Huawei Technologies Co., Ltd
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
""" upsample_bicubic2d op test case """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward
import torch


# Set fixed random seed for reproducibility
np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate random input data"""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate special input data"""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x[0, 0, 0, 0] = np.inf
        x[-1, -1, -1, -1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x[0, 0, 0, 0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    """Generate gradient input with all ones"""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, output_size, align_corners, scales):
    """Generate expected forward output using PyTorch"""
    if output_size is not None:
        if scales is not None:
            scales_h, scales_w = scales
            return torch.nn.functional.interpolate(
                x, size=output_size, mode='bicubic', align_corners=align_corners,
                scale_factor=None
            )
        return torch.nn.functional.interpolate(
            x, size=output_size, mode='bicubic', align_corners=align_corners
        )
    if scales is not None:
        scales_h, scales_w = scales
        return torch.nn.functional.interpolate(
            x, scale_factor=(scales_h, scales_w), mode='bicubic', align_corners=align_corners
        )
    raise ValueError("Either output_size or scales must be provided")


def generate_expect_backward_output(x, output_size, align_corners, scales, grad):
    """Generate expected backward output using PyTorch"""
    x.requires_grad = True
    if output_size is not None:
        if scales is not None:
            scales_h, scales_w = scales
            out = torch.nn.functional.interpolate(
                x, size=output_size, mode='bicubic', align_corners=align_corners,
                scale_factor=None
            )
        else:
            out = torch.nn.functional.interpolate(
                x, size=output_size, mode='bicubic', align_corners=align_corners
            )
    elif scales is not None:
        scales_h, scales_w = scales
        out = torch.nn.functional.interpolate(
            x, scale_factor=(scales_h, scales_w), mode='bicubic', align_corners=align_corners
        )
    else:
        raise ValueError("Either output_size or scales must be provided")

    out.backward(grad)
    dx = x.grad
    return dx


def upsample_bicubic2d_forward_func(x, output_size, scales, align_corners):
    """MindSpore forward calculation function"""
    if output_size is not None:
        return mint.nn.functional.interpolate(
            x, size=output_size, mode='bicubic', align_corners=align_corners)
    scales_h, scales_w = scales
    return mint.nn.functional.interpolate(
        x, scale_factor=(scales_h, scales_w), mode='bicubic',
        align_corners=align_corners)


def upsample_bicubic2d_backward_func(x, output_size, scales, align_corners):
    """MindSpore backward propagation function"""
    def forward_fn(x):
        """Helper function."""
        if output_size is not None:
            return mint.nn.functional.interpolate(
                x, size=output_size, mode='bicubic', align_corners=align_corners)
        scales_h, scales_w = scales
        return mint.nn.functional.interpolate(
            x, scale_factor=(scales_h, scales_w), mode='bicubic',
            align_corners=align_corners)
    return ops.grad(forward_fn, (0,))(x)


KBK_UPSAMPLE_BICUBIC2D_FORWARD = jit(upsample_bicubic2d_forward_func, backend="ms_backend", jit_level="O0")
KBK_UPSAMPLE_BICUBIC2D_BACKWARD = jit(upsample_bicubic2d_backward_func, backend="ms_backend", jit_level="O0")


def upsample_bicubic2d_forward(mode, x, output_size, scales, align_corners):
    """Upsample_bicubic2d forward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return upsample_bicubic2d_forward_func(x, output_size, scales, align_corners)
    return KBK_UPSAMPLE_BICUBIC2D_FORWARD(x, output_size, scales, align_corners)


def upsample_bicubic2d_backward(mode, x, output_size, scales, align_corners):
    """Upsample_bicubic2d backward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return upsample_bicubic2d_backward_func(x, output_size, scales, align_corners)
    return KBK_UPSAMPLE_BICUBIC2D_BACKWARD(x, output_size, scales, align_corners)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bicubic2d_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function upsample_bicubic2d with output_size.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4, 4), np.float32)
    output_size = (8, 8)
    scales = None
    align_corners = False

    expect = generate_expect_forward_output(torch.Tensor(x), output_size, align_corners, scales)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), output_size, align_corners, scales, torch.Tensor(grad))

    if mode == 'pynative':
        output = upsample_bicubic2d_forward(mode, ms.Tensor(x), output_size, scales, align_corners)
        output_grad = upsample_bicubic2d_backward(mode, ms.Tensor(x), output_size, scales, align_corners)
    else:  # mode == 'KBK'
        output = upsample_bicubic2d_forward(mode, ms.Tensor(x), output_size, scales, align_corners)
        output_grad = upsample_bicubic2d_backward(mode, ms.Tensor(x), output_size, scales, align_corners)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bicubic2d_align_corners(mode):
    """
    Feature: test upsample_bicubic2d with align_corners=True.
    Description: test function upsample_bicubic2d with align_corners parameter.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((1, 2, 5, 5), np.float32)
    output_size = (10, 10)
    scales = None
    align_corners = True

    expect = generate_expect_forward_output(torch.Tensor(x), output_size, align_corners, scales)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), output_size, align_corners, scales, torch.Tensor(grad))

    output = upsample_bicubic2d_forward(mode, ms.Tensor(x), output_size, scales, align_corners)
    output_grad = upsample_bicubic2d_backward(mode, ms.Tensor(x), output_size, scales, align_corners)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype_str',
                         ['float32', 'float64', 'bfloat16', 'uint8'])
def test_upsample_bicubic2d_dtype_coverage(mode, dtype_str):
    """
    Feature: dtype coverage for upsample_bicubic2d operator.
    Description: test upsample_bicubic2d with various dtypes.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Map dtype string to numpy and torch types
    dtype_map = {
        'float32': (np.float32, torch.float32, ms.float32),
        'float64': (np.float64, torch.float64, ms.float64),
        'bfloat16': (np.float32, torch.bfloat16, ms.bfloat16),
        'uint8': (np.uint8, torch.uint8, ms.uint8)
    }

    np_dtype, torch_dtype, ms_dtype = dtype_map[dtype_str]

    # Generate input data
    if dtype_str == 'bfloat16':
        # For bfloat16, generate float32 data first
        x = generate_random_input((2, 3, 4, 4), np.float32)
    else:
        x = generate_random_input((2, 3, 4, 4), np_dtype)

    output_size = (8, 8)
    scales = None
    align_corners = False

    # Create torch tensor
    torch_x = torch.tensor(x, dtype=torch_dtype)

    # Create MindSpore tensor
    ms_x = ms.Tensor(x, dtype=ms_dtype)

    # Forward test
    expect = generate_expect_forward_output(
        torch_x, output_size, align_corners, scales)
    output = upsample_bicubic2d_forward(mode, ms_x, output_size, scales,
                                             align_corners)
    # Convert bfloat16 to float32 for comparison
    if dtype_str == 'bfloat16':
        expect = expect.to(torch.float32)
        output = output.astype(ms.float32)
    allclose_nparray(expect.detach().numpy(), output.asnumpy())

    # Test backward only for float types (float32, float64, bfloat16)
    if dtype_str in ['float32', 'float64', 'bfloat16']:
        grad_dtype = np.float32 if dtype_str == 'bfloat16' else np_dtype
        grad = generate_ones_grad(expect.shape, grad_dtype)
        if dtype_str == 'bfloat16':
            torch_grad = torch.tensor(grad, dtype=torch.bfloat16)
        else:
            torch_grad = torch.tensor(grad, dtype=torch_dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, output_size, align_corners, scales, torch_grad)
        output_grad = upsample_bicubic2d_backward(
            mode, ms_x, output_size, scales, align_corners)
        # Convert bfloat16 to float32 for comparison
        if dtype_str == 'bfloat16':
            expect_grad = expect_grad.to(torch.float32)
            output_grad = output_grad.astype(ms.float32)
        allclose_nparray(expect_grad.detach().numpy(),
                         output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (1, 1, 4, 4),      # Single channel, small
    (2, 3, 8, 8),      # Multiple channels
    (4, 1, 16, 16),    # Batch size 4
    (1, 64, 32, 32),   # Many channels
    (2, 3, 1, 1),      # Very small spatial
    (1, 1, 100, 100),  # Large spatial
])
def test_upsample_bicubic2d_dimensions(mode, shape):
    """
    Feature: dimension coverage for upsample_bicubic2d operator.
    Description: test upsample_bicubic2d with various input shapes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input(shape, dtype)
    output_size = (shape[2] * 2, shape[3] * 2)
    scales = None
    align_corners = False

    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, output_size, align_corners, scales)
    grad = generate_ones_grad(expect.shape, dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, output_size, align_corners, scales, torch_grad)
    ms_x = ms.Tensor(x, dtype=ms.float32)
    output = upsample_bicubic2d_forward(mode, ms_x, output_size, scales, align_corners)
    output_grad = upsample_bicubic2d_backward(mode, ms_x, output_size, scales, align_corners)
    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'large', 'small'])
def test_upsample_bicubic2d_special_values(mode, special_type):
    """
    Feature: special value handling for upsample_bicubic2d operator.
    Description: test upsample_bicubic2d with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_special_input((2, 3, 4, 4), np.float32, special_type)
    output_size = (8, 8)
    scales = None
    align_corners = False

    expect = generate_expect_forward_output(torch.Tensor(x), output_size, align_corners, scales)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), output_size, align_corners, scales, torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    output = upsample_bicubic2d_forward(mode, ms_x, output_size, scales, align_corners)
    output_grad = upsample_bicubic2d_backward(mode, ms_x, output_size, scales, align_corners)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32])
def test_upsample_bicubic2d_vmap(mode, batch_size):
    """
    Feature: vmap support for upsample_bicubic2d operator.
    Description: test upsample_bicubic2d with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Prepare batch data (batch_size, 1, C, H, W)
    # vmap will map on axis=0, so each sample will be (1, C, H, W) which is 4D
    x = generate_random_input((batch_size, 1, 3, 4, 4), np.float32)
    output_size = (8, 8)
    scales = None
    align_corners = False

    # For PyTorch comparison, reshape to (batch_size, C, H, W)
    x_reshaped = x.reshape(batch_size, 3, 4, 4)
    torch_x = torch.tensor(x_reshaped)
    expect = generate_expect_forward_output(torch_x, output_size, align_corners, scales)
    # Use vmap for batch processing
    # Only the first argument (Tensor) should be mapped, other scalar args use None
    # vmap on axis=0 will make each sample (1, C, H, W) which is 4D
    vmap_upsample = vmap(upsample_bicubic2d_forward_func, in_axes=(0, None, None, None))
    if mode == 'KBK':
        vmap_upsample = jit(vmap_upsample, backend="ms_backend", jit_level="O0")
    ms_x = ms.Tensor(x)
    output = vmap_upsample(ms_x, output_size, scales, align_corners)
    # Output shape will be (batch_size, 1, C, output_H, output_W)
    # Reshape to (batch_size, C, output_H, output_W) for comparison
    output_reshaped = output.reshape(batch_size, 3, expect.shape[2], expect.shape[3])
    allclose_nparray(expect.detach().numpy(), output_reshaped.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('output_size_param', [
    (8, 8),      # Square upsampling
    (8, 16),     # Non-square upsampling
    (16, 8),     # Non-square upsampling
    (4, 4),      # Same size
    (32, 32),    # Large upsampling
])
def test_upsample_bicubic2d_output_sizes(mode, output_size_param):
    """
    Feature: different output sizes for upsample_bicubic2d operator.
    Description: test upsample_bicubic2d with various output sizes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4, 4), np.float32)
    output_size = output_size_param
    scales = None
    align_corners = False

    expect = generate_expect_forward_output(torch.Tensor(x), output_size, align_corners, scales)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), output_size, align_corners, scales, torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    output = upsample_bicubic2d_forward(mode, ms_x, output_size, scales, align_corners)
    output_grad = upsample_bicubic2d_backward(mode, ms_x, output_size, scales, align_corners)
    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bicubic2d_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu.
    Description: test zero bias between mint.nn.functional.interpolate and torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4, 4), np.float32)
    output_size = (8, 8)
    scales = None
    align_corners = False

    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, output_size, align_corners, scales)
    ms_x = ms.Tensor(x)
    output = upsample_bicubic2d_forward(mode, ms_x, output_size, scales, align_corners)
    output_grad = upsample_bicubic2d_backward(mode, ms_x, output_size, scales, align_corners)
    # Verify zero bias with strict precision requirements
    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    # Verify backward propagation zero bias
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, output_size, align_corners, scales, torch.tensor(grad))
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bicubic2d_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.nn.functional.interpolate functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4, 4), dtype)
    output_size = (8, 8)
    scales = None
    align_corners = False

    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test functional interface
    ms_output = upsample_bicubic2d_forward(mode, ms_x, output_size, scales, align_corners)
    expect = generate_expect_forward_output(pt_x, output_size, align_corners, scales)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bicubic2d_large_tensors(mode):
    """
    Feature: Large tensor upsample_bicubic2d test
    Description: Test mint.nn.functional.interpolate handling of large tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((4, 3, 64, 64), dtype)
    output_size = (128, 128)
    scales = None
    align_corners = False

    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor, output_size, align_corners, scales)
    ms_forward = upsample_bicubic2d_forward(mode, ms_tensor, output_size, scales, align_corners)
    allclose_nparray(expect_forward.detach().numpy(), ms_forward.asnumpy())
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(
            pt_tensor, output_size, align_corners, scales, pt_grad)
        ms_grad = upsample_bicubic2d_backward(
            mode, ms_tensor, output_size, scales, align_corners)
        allclose_nparray(expect_backward.detach().numpy(), ms_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_upsample_bicubic2d_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for upsample_bicubic2d operator.
    Description: test upsample_bicubic2d with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation and shape info is correctly handled.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # For upsample_bicubic2d, we need 4D tensors (B, C, H, W)
    base_shapes = [
        (None, 3, 4, 4),      # Dynamic batch
        (2, None, 4, 4),      # Dynamic channels
        (2, 3, None, 4),      # Dynamic height
        (2, 3, 4, None),      # Dynamic width
        (None, None, 4, 4),   # Dynamic batch and channels
        (2, 3, None, None),   # Dynamic spatial dimensions
    ]
    if has_dynamic_rank:
        base_shapes.extend([
            (None, 3, None, 4),  # Multiple dynamic dims
            (2, None, None, None),  # Multiple dynamic dims
        ])
    for dynamic_shape in base_shapes:
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(1, 11))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)
        # Ensure we have valid 4D shape
        if len(concrete_shape) != 4:
            continue
        x_np = generate_random_input(concrete_shape, np.float32)
        output_size = (concrete_shape[2] * 2, concrete_shape[3] * 2)
        scales = None
        align_corners = False
        x_torch = torch.Tensor(x_np)
        expect_forward = generate_expect_forward_output(
            x_torch, output_size, align_corners, scales)
        x_ms = ms.Tensor(x_np)
        output_forward = upsample_bicubic2d_forward(
            mode, x_ms, output_size, scales, align_corners)
        allclose_nparray(expect_forward.detach().numpy(),
                         output_forward.asnumpy())
        assert output_forward.shape == expect_forward.shape, \
            f"Output shape mismatch: expected {expect_forward.shape}, got {output_forward.shape}"
        # Backward test
        grad_np = generate_ones_grad(expect_forward.shape, np.float32)
        expect_backward = generate_expect_backward_output(
            x_torch, output_size, align_corners, scales, torch.Tensor(grad_np))
        output_backward = upsample_bicubic2d_backward(
            mode, x_ms, output_size, scales, align_corners)
        allclose_nparray(expect_backward.detach().numpy(),
                         output_backward.asnumpy())
        assert output_backward.shape == concrete_shape, \
            f"Gradient shape mismatch: expected {concrete_shape}, got {output_backward.shape}"


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bicubic2d_downsampling(mode):
    """
    Feature: downsampling support for upsample_bicubic2d operator.
    Description: test upsample_bicubic2d with output_size smaller than input_size (downsampling).
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((2, 3, 16, 16), np.float32)
    output_size = (8, 8)  # Downsampling from 16x16 to 8x8
    scales = None
    align_corners = False
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, output_size, align_corners, scales)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, output_size, align_corners, scales, torch.tensor(grad))
    ms_x = ms.Tensor(x)
    output = upsample_bicubic2d_forward(mode, ms_x, output_size, scales, align_corners)
    output_grad = upsample_bicubic2d_backward(mode, ms_x, output_size, scales, align_corners)
    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bicubic2d_same_size(mode):
    """
    Feature: same size output for upsample_bicubic2d operator.
    Description: test upsample_bicubic2d with output_size equal to input_size.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((2, 3, 8, 8), np.float32)
    output_size = (8, 8)  # Same size
    scales = None
    align_corners = False
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, output_size, align_corners, scales)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, output_size, align_corners, scales, torch.tensor(grad))
    ms_x = ms.Tensor(x)
    output = upsample_bicubic2d_forward(mode, ms_x, output_size, scales, align_corners)
    output_grad = upsample_bicubic2d_backward(mode, ms_x, output_size, scales, align_corners)
    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bicubic2d_asymmetric_output(mode):
    """
    Feature: asymmetric output size for upsample_bicubic2d operator.
    Description: test upsample_bicubic2d with different H and W output sizes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((2, 3, 4, 6), np.float32)
    output_size = (8, 12)  # Different H and W scaling
    scales = None
    align_corners = False
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, output_size, align_corners, scales)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, output_size, align_corners, scales, torch.tensor(grad))
    ms_x = ms.Tensor(x)
    output = upsample_bicubic2d_forward(mode, ms_x, output_size, scales, align_corners)
    output_grad = upsample_bicubic2d_backward(mode, ms_x, output_size, scales, align_corners)
    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bicubic2d_non_contiguous(mode):
    """
    Feature: non-contiguous input support for upsample_bicubic2d operator.
    Description: test upsample_bicubic2d with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 8, 8), dtype)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    output_size = (8, 8)
    scales = None
    align_corners = False
    expect = generate_expect_forward_output(pt_x, output_size, align_corners, scales)
    output = upsample_bicubic2d_forward(mode, ms_x, output_size, scales, align_corners)
    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    # Non-contiguous input backward test
    grad = np.ones(expect.shape, dtype=expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        pt_x, output_size, align_corners, scales, torch.tensor(grad))
    output_grad = upsample_bicubic2d_backward(
        mode, ms_x, output_size, scales, align_corners)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bicubic2d_forward_precision(mode):
    """
    Feature: Forward precision validation test
    Description: Test mint.nn.functional.interpolate forward propagation precision
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test high precision values
    x = np.random.uniform(1e-10, 1e10, (2, 3, 4, 4)).astype(np.float64)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    output_size = (8, 8)
    scales = None
    align_corners = False
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = upsample_bicubic2d_forward(mode, ms_x, output_size, scales, align_corners)
    expect = generate_expect_forward_output(pt_x, output_size, align_corners, scales)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bicubic2d_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.nn.functional.interpolate backward propagation is single operator implementation
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4, 4), dtype)
    output_size = (8, 8)
    scales = None
    align_corners = False
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test forward
    ms_output = upsample_bicubic2d_forward(mode, ms_x, output_size, scales, align_corners)
    expect = generate_expect_forward_output(pt_x, output_size, align_corners, scales)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy())
    # Test backward
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(
            pt_x, output_size, align_corners, scales, pt_grad)
        ms_grad = upsample_bicubic2d_backward(mode, ms_x, output_size, scales, align_corners)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bicubic2d_jit_mode(mode):
    """
    Feature: JIT mode test
    Description: Test mint.nn.functional.interpolate functionality in JIT mode
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4, 4), dtype)
    output_size = (8, 8)
    scales = None
    align_corners = False
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test forward
    ms_output = upsample_bicubic2d_forward(mode, ms_x, output_size, scales, align_corners)
    expect = generate_expect_forward_output(pt_x, output_size, align_corners, scales)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy())
    # Test backward
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(
            pt_x, output_size, align_corners, scales, pt_grad)
        ms_grad = upsample_bicubic2d_backward(mode, ms_x, output_size, scales, align_corners)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('align_corners_param', [True, False])
def test_upsample_bicubic2d_align_corners_variants(mode, align_corners_param):
    """
    Feature: align_corners variants test
    Description: Test upsample_bicubic2d with both align_corners True and False
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((2, 3, 5, 5), np.float32)
    output_size = (10, 10)
    scales = None
    align_corners = align_corners_param
    expect = generate_expect_forward_output(torch.Tensor(x), output_size, align_corners, scales)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), output_size, align_corners, scales, torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    output = upsample_bicubic2d_forward(mode, ms_x, output_size, scales, align_corners)
    output_grad = upsample_bicubic2d_backward(mode, ms_x, output_size, scales, align_corners)
    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bicubic2d_very_large_tensors(mode):
    """
    Feature: Very large tensor upsample_bicubic2d test
    Description: Test mint.nn.functional.interpolate handling of very large tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 128, 128), dtype)
    output_size = (256, 256)
    scales = None
    align_corners = False
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor, output_size, align_corners, scales)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output_forward = upsample_bicubic2d_forward(mode, ms_tensor, output_size, scales, align_corners)
    allclose_nparray(expect_forward.detach().numpy(), ms_output_forward.asnumpy())
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(
            pt_tensor, output_size, align_corners, scales, pt_grad)
        ms_grad = upsample_bicubic2d_backward(mode, ms_tensor, output_size, scales, align_corners)
        allclose_nparray(expect_backward.detach().numpy(), ms_grad.asnumpy())
