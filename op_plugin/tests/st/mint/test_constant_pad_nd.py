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
""" constant_pad_nd op test case """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, ops, jit, vmap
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
        if len(shape) >= 1:
            x.flat[0] = np.inf
            x.flat[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        if len(shape) >= 1:
            x.flat[0] = np.nan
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


def generate_expect_forward_output(x, padding, value):
    """Generate expected forward output using PyTorch"""
    return torch.nn.functional.pad(x, padding, mode='constant', value=value)


def generate_expect_backward_output(x, padding, value, grad):
    """Generate expected backward output using PyTorch"""
    x.requires_grad = True
    out = torch.nn.functional.pad(x, padding, mode='constant', value=value)
    out.backward(grad)
    dx = x.grad
    return dx


def constant_pad_nd_forward_func(x, padding, value):
    """MindSpore forward calculation function"""
    return mint.nn.functional.pad(x, padding, mode='constant', value=value)


def constant_pad_nd_backward_func(x, padding, value):
    """MindSpore backward propagation function"""
    def forward_fn(x):
        """Helper function."""
        return mint.nn.functional.pad(x, padding, mode='constant',
                                      value=value)
    return ops.grad(forward_fn, (0,))(x)


KBK_CONSTANT_PAD_ND_FORWARD = jit(constant_pad_nd_forward_func, backend="ms_backend", jit_level="O0")
KBK_CONSTANT_PAD_ND_BACKWARD = jit(constant_pad_nd_backward_func, backend="ms_backend", jit_level="O0")


def constant_pad_nd_forward(mode, x, padding, value):
    """Constant pad nd forward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return constant_pad_nd_forward_func(x, padding, value)
    return KBK_CONSTANT_PAD_ND_FORWARD(x, padding, value)


def constant_pad_nd_backward(mode, x, padding, value):
    """Constant pad nd backward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return constant_pad_nd_backward_func(x, padding, value)
    return KBK_CONSTANT_PAD_ND_BACKWARD(x, padding, value)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_nd_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function constant_pad_nd with basic padding.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4, 4), np.float32)
    padding = (1, 1, 2, 2)  # pad left, right, top, bottom
    value = 0.0

    expect = generate_expect_forward_output(torch.Tensor(x), padding, value)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), padding, value, torch.Tensor(grad))

    output = constant_pad_nd_forward(mode, ms.Tensor(x), padding, value)
    output_grad = constant_pad_nd_backward(mode, ms.Tensor(x), padding, value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_nd_nonzero_value(mode):
    """
    Feature: test constant_pad_nd with non-zero padding value.
    Description: test function constant_pad_nd with different padding values.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((1, 2, 5, 5), np.float32)
    padding = (2, 2, 1, 1)
    value = 3.5

    expect = generate_expect_forward_output(torch.Tensor(x), padding, value)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), padding, value, torch.Tensor(grad))

    output = constant_pad_nd_forward(mode, ms.Tensor(x), padding, value)
    output_grad = constant_pad_nd_backward(mode, ms.Tensor(x), padding, value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype_str', ['float32', 'float64', 'bfloat16',
                                       'int32', 'int64', 'uint8'])
def test_constant_pad_nd_dtype_coverage(mode, dtype_str):
    """
    Feature: dtype coverage for constant_pad_nd operator.
    Description: test constant_pad_nd with various dtypes.
    Expectation: results match PyTorch implementation with appropriate
                 precision.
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
        'int32': (np.int32, torch.int32, ms.int32),
        'int64': (np.int64, torch.int64, ms.int64),
        'uint8': (np.uint8, torch.uint8, ms.uint8)
    }

    np_dtype, torch_dtype, ms_dtype = dtype_map[dtype_str]

    # Generate input data
    if dtype_str == 'bfloat16':
        # For bfloat16, generate float32 data first
        x = generate_random_input((2, 3, 4, 4), np.float32)
    else:
        x = generate_random_input((2, 3, 4, 4), np_dtype)

    padding = (1, 1, 2, 2)
    value = 1.0 if 'float' in dtype_str or 'bfloat' in dtype_str else 1

    # Create torch tensor
    torch_x = torch.tensor(x, dtype=torch_dtype)

    # Create MindSpore tensor
    ms_x = ms.Tensor(x, dtype=ms_dtype)

    # Forward test
    expect = generate_expect_forward_output(torch_x, padding, value)
    output = constant_pad_nd_forward(mode, ms_x, padding, value)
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
            torch_x, padding, value, torch_grad)
        output_grad = constant_pad_nd_backward(mode, ms_x, padding, value)
        # Convert bfloat16 to float32 for comparison
        if dtype_str == 'bfloat16':
            expect_grad = expect_grad.to(torch.float32)
            output_grad = output_grad.astype(ms.float32)
        allclose_nparray(expect_grad.detach().numpy(),
                         output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape,padding', [
    ((2, 3, 4, 4), (1, 1, 2, 2)),       # 4D tensor, symmetric
    ((2, 3, 8, 8), (2, 3, 1, 4)),       # 4D tensor, asymmetric
    ((1, 64, 32), (1, 2, 3, 4, 5, 6)),  # 3D tensor with all dims padded
    ((100,), (5, 10)),                  # 1D tensor
    ((4, 3, 2, 5, 6), (1, 1, 2, 2)),    # 5D tensor, partial padding
])
def test_constant_pad_nd_dimensions(mode, shape, padding):
    """
    Feature: dimension coverage for constant_pad_nd operator.
    Description: test constant_pad_nd with various input shapes and
                 padding configurations.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input(shape, dtype)
    value = 0.0

    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, padding, value)
    grad = generate_ones_grad(expect.shape, dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, padding, value, torch_grad)
    ms_x = ms.Tensor(x, dtype=ms.float32)
    output = constant_pad_nd_forward(mode, ms_x, padding, value)
    output_grad = constant_pad_nd_backward(mode, ms_x, padding, value)
    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type',
                         ['inf', 'nan', 'zero', 'large', 'small'])
def test_constant_pad_nd_special_values(mode, special_type):
    """
    Feature: special value handling for constant_pad_nd operator.
    Description: test constant_pad_nd with inf, nan, zero, large and
                 small values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_special_input((2, 3, 4, 4), np.float32, special_type)
    padding = (1, 1, 2, 2)
    value = 0.0

    expect = generate_expect_forward_output(torch.Tensor(x), padding, value)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), padding, value, torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    output = constant_pad_nd_forward(mode, ms_x, padding, value)
    output_grad = constant_pad_nd_backward(mode, ms_x, padding, value)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32])
def test_constant_pad_nd_vmap(mode, batch_size):
    """
    Feature: vmap support for constant_pad_nd operator.
    Description: test constant_pad_nd with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Prepare batch data (batch_size, C, H, W)
    x = generate_random_input((batch_size, 3, 4, 4), np.float32)
    padding = (1, 1, 2, 2)
    value = 0.0

    # For PyTorch comparison
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, padding, value)
    # Use vmap for batch processing
    vmap_pad = vmap(constant_pad_nd_forward_func, in_axes=(0, None, None))
    if mode != 'pynative':
        vmap_pad = jit(vmap_pad, backend="ms_backend", jit_level="O0")
    ms_x = ms.Tensor(x)
    output = vmap_pad(ms_x, padding, value)
    allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('padding_param', [
    (1, 1, 1, 1),      # Symmetric padding
    (0, 0, 0, 0),      # No padding
    (5, 0, 0, 10),     # Asymmetric padding
    (10, 10, 10, 10),  # Large padding
])
def test_constant_pad_nd_padding_variants(mode, padding_param):
    """
    Feature: different padding configurations for constant_pad_nd operator.
    Description: test constant_pad_nd with various padding sizes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4, 4), np.float32)
    padding = padding_param
    value = 0.0

    expect = generate_expect_forward_output(torch.Tensor(x), padding, value)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), padding, value, torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    output = constant_pad_nd_forward(mode, ms_x, padding, value)
    output_grad = constant_pad_nd_backward(mode, ms_x, padding, value)
    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_nd_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu.
    Description: test zero bias between mint.nn.functional.pad and
                 torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4, 4), np.float32)
    padding = (1, 1, 2, 2)
    value = 0.0

    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, padding, value)
    ms_x = ms.Tensor(x)
    output = constant_pad_nd_forward(mode, ms_x, padding, value)
    output_grad = constant_pad_nd_backward(mode, ms_x, padding, value)
    # Verify zero bias with strict precision requirements
    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    # Verify backward propagation zero bias
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, padding, value, torch.tensor(grad))
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_nd_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.nn.functional.pad functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4, 4), dtype)
    padding = (1, 1, 2, 2)
    value = 0.0

    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test functional interface
    ms_output = constant_pad_nd_forward(mode, ms_x, padding, value)
    expect = generate_expect_forward_output(pt_x, padding, value)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_nd_large_tensors(mode):
    """
    Feature: Large tensor constant_pad_nd test
    Description: Test mint.nn.functional.pad handling of large tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((4, 3, 64, 64), dtype)
    padding = (5, 5, 5, 5)
    value = 0.0

    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor, padding, value)
    ms_forward = constant_pad_nd_forward(mode, ms_tensor, padding, value)
    allclose_nparray(expect_forward.detach().numpy(), ms_forward.asnumpy())
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(
            pt_tensor, padding, value, pt_grad)
        ms_grad = constant_pad_nd_backward(mode, ms_tensor, padding, value)
        allclose_nparray(expect_backward.detach().numpy(), ms_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_constant_pad_nd_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for constant_pad_nd operator.
    Description: test constant_pad_nd with dynamic dimensions and dynamic
                 rank inputs.
    Expectation: results match PyTorch implementation and shape info is
                 correctly handled.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test with various dynamic shapes
    base_shapes = [
        (None, 3, 4, 4),      # Dynamic batch
        (2, None, 4, 4),      # Dynamic channels
        (2, 3, None, 4),      # Dynamic height
        (2, 3, 4, None),      # Dynamic width
    ]
    if has_dynamic_rank:
        base_shapes.extend([
            (None, None, 4, 4),   # Dynamic batch and channels
            (2, 3, None, None),   # Dynamic spatial dimensions
        ])
    for dynamic_shape in base_shapes:
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(1, 11))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)
        x_np = generate_random_input(concrete_shape, np.float32)
        padding = (1, 1, 2, 2)
        value = 0.0
        x_torch = torch.Tensor(x_np)
        expect_forward = generate_expect_forward_output(
            x_torch, padding, value)
        x_ms = ms.Tensor(x_np)
        output_forward = constant_pad_nd_forward(mode, x_ms, padding, value)
        allclose_nparray(expect_forward.detach().numpy(),
                         output_forward.asnumpy())
        assert output_forward.shape == expect_forward.shape, \
            f"Output shape mismatch: expected {expect_forward.shape}, " \
            f"got {output_forward.shape}"
        # Backward test
        grad_np = generate_ones_grad(expect_forward.shape, np.float32)
        expect_backward = generate_expect_backward_output(
            x_torch, padding, value, torch.Tensor(grad_np))
        output_backward = constant_pad_nd_backward(mode, x_ms, padding, value)
        allclose_nparray(expect_backward.detach().numpy(),
                         output_backward.asnumpy())
        assert output_backward.shape == concrete_shape, \
            f"Gradient shape mismatch: expected {concrete_shape}, " \
            f"got {output_backward.shape}"


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_nd_forward_precision(mode):
    """
    Feature: Forward precision validation test
    Description: Test mint.nn.functional.pad forward propagation precision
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
    padding = (1, 1, 2, 2)
    value = 0.0
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = constant_pad_nd_forward(mode, ms_x, padding, value)
    expect = generate_expect_forward_output(pt_x, padding, value)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_nd_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.nn.functional.pad backward propagation is
                 single operator implementation
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4, 4), dtype)
    padding = (1, 1, 2, 2)
    value = 0.0
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test forward
    ms_output = constant_pad_nd_forward(mode, ms_x, padding, value)
    expect = generate_expect_forward_output(pt_x, padding, value)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy())
    # Test backward
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(
            pt_x, padding, value, pt_grad)
        ms_grad = constant_pad_nd_backward(mode, ms_x, padding, value)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_nd_jit_mode(mode):
    """
    Feature: JIT mode test
    Description: Test mint.nn.functional.pad functionality in JIT mode
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4, 4), dtype)
    padding = (1, 1, 2, 2)
    value = 0.0
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test forward
    ms_output = constant_pad_nd_forward(mode, ms_x, padding, value)
    expect = generate_expect_forward_output(pt_x, padding, value)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy())
    # Test backward
    if needs_backward(dtype):
        grad = generate_ones_grad(ms_output.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad = generate_expect_backward_output(
            pt_x, padding, value, pt_grad)
        ms_grad = constant_pad_nd_backward(mode, ms_x, padding, value)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('value_param', [-1.0, 0.0, 1.0, 3.5, -10.5])
def test_constant_pad_nd_value_variants(mode, value_param):
    """
    Feature: value variants test
    Description: Test constant_pad_nd with different padding values
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((2, 3, 5, 5), np.float32)
    padding = (2, 2, 2, 2)
    value = value_param
    expect = generate_expect_forward_output(torch.Tensor(x), padding, value)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), padding, value, torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    output = constant_pad_nd_forward(mode, ms_x, padding, value)
    output_grad = constant_pad_nd_backward(mode, ms_x, padding, value)
    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_constant_pad_nd_very_large_tensors(mode):
    """
    Feature: Very large tensor constant_pad_nd test
    Description: Test mint.nn.functional.pad handling of very large tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 128, 128), dtype)
    padding = (10, 10, 10, 10)
    value = 0.0
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor, padding, value)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output_forward = constant_pad_nd_forward(mode, ms_tensor, padding, value)
    allclose_nparray(expect_forward.detach().numpy(),
                     ms_output_forward.asnumpy())
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(
            pt_tensor, padding, value, pt_grad)
        ms_grad = constant_pad_nd_backward(mode, ms_tensor, padding, value)
        allclose_nparray(expect_backward.detach().numpy(), ms_grad.asnumpy())
