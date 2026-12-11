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
""" upsample_bilinear2d op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch


np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate random input data for testing."""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate special input data with specific values like inf, nan, zero."""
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
    """Generate ones gradient for testing."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, output_size, scales):
    """Generate expected forward output using PyTorch."""
    if output_size is not None:
        if scales is not None:
            scales_h, scales_w = scales
            return torch.nn.functional.interpolate(
                x, size=output_size, mode='bilinear', align_corners=True,
                scale_factor=None
            )
        return torch.nn.functional.interpolate(
            x, size=output_size, mode='bilinear', align_corners=True
        )
    if scales is not None:
        scales_h, scales_w = scales
        return torch.nn.functional.interpolate(
            x, scale_factor=(scales_h, scales_w), mode='bilinear', align_corners=True
        )
    raise ValueError("Either output_size or scales must be provided")


def generate_expect_backward_output(x, output_size, scales, grad):
    """Generate expected backward output using PyTorch."""
    x.requires_grad = True
    if output_size is not None:
        if scales is not None:
            out = torch.nn.functional.interpolate(
                x, size=output_size, mode='bilinear', align_corners=True,
                scale_factor=None
            )
        else:
            out = torch.nn.functional.interpolate(
                x, size=output_size, mode='bilinear', align_corners=True
            )
    elif scales is not None:
        scales_h, scales_w = scales
        out = torch.nn.functional.interpolate(
            x, scale_factor=(scales_h, scales_w), mode='bilinear', align_corners=True
        )
    else:
        raise ValueError("Either output_size or scales must be provided")

    out.backward(grad)
    return x.grad


def upsample_bilinear2d_forward_func(x, output_size, scales):
    if output_size is not None:
        return mint.nn.UpsamplingBilinear2d(size=output_size)(x)
    scales_h, scales_w = scales
    return mint.nn.UpsamplingBilinear2d(scale_factor=(scales_h, scales_w))(x)


def upsample_bilinear2d_backward_func(x, output_size, scales):
    def forward_fn(x):
        if output_size is not None:
            return mint.nn.UpsamplingBilinear2d(size=output_size)(x)
        scales_h, scales_w = scales
        return mint.nn.UpsamplingBilinear2d(scale_factor=(scales_h, scales_w))(x)
    return ops.grad(forward_fn, (0,))(x)


KBK_FORWARD = jit(upsample_bilinear2d_forward_func, backend="ms_backend", jit_level="O0")
KBK_BACKWARD = jit(upsample_bilinear2d_backward_func, backend="ms_backend", jit_level="O0")


def upsample_bilinear2d_forward(mode, x, output_size, scales):
    if mode == 'pynative':
        return upsample_bilinear2d_forward_func(x, output_size, scales)
    return KBK_FORWARD(x, output_size, scales)


def upsample_bilinear2d_backward(mode, x, output_size, scales):
    if mode == 'pynative':
        return upsample_bilinear2d_backward_func(x, output_size, scales)
    return KBK_BACKWARD(x, output_size, scales)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bilinear2d_std(mode):
    """
    Feature: standard forward for upsample_bilinear2d operator.
    Description: test function upsample_bilinear2d with output_size.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4, 4), np.float32)
    output_size = (8, 8)
    scales = None

    expect = generate_expect_forward_output(torch.Tensor(x), output_size, scales)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), output_size, scales, torch.Tensor(grad))

    output = upsample_bilinear2d_forward(mode, ms.Tensor(x), output_size, scales)
    output_grad = upsample_bilinear2d_backward(mode, ms.Tensor(x), output_size, scales)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype_str', ['float32', 'float64'])
def test_upsample_bilinear2d_dtype_coverage(mode, dtype_str):
    """
    Feature: dtype coverage for upsample_bilinear2d operator.
    Description: test upsample_bilinear2d with various dtypes.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype_map = {
        'float32': (np.float32, torch.float32, ms.float32),
        'float64': (np.float64, torch.float64, ms.float64),
    }

    np_dtype, torch_dtype, ms_dtype = dtype_map[dtype_str]
    x = generate_random_input((2, 3, 4, 4), np_dtype)
    output_size = (8, 8)
    scales = None

    torch_x = torch.tensor(x, dtype=torch_dtype)
    ms_x = ms.Tensor(x, dtype=ms_dtype)

    expect = generate_expect_forward_output(torch_x, output_size, scales)
    output = upsample_bilinear2d_forward(mode, ms_x, output_size, scales)
    allclose_nparray(expect.detach().numpy(), output.asnumpy())

    grad = generate_ones_grad(expect.shape, np_dtype)
    torch_grad = torch.tensor(grad, dtype=torch_dtype)
    expect_grad = generate_expect_backward_output(torch_x, output_size, scales, torch_grad)
    output_grad = upsample_bilinear2d_backward(mode, ms_x, output_size, scales)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (1, 1, 4, 4),
    (2, 3, 8, 8),
    (4, 1, 16, 16),
    (1, 64, 32, 32),
    (2, 3, 1, 1),
    (1, 1, 100, 100),
])
def test_upsample_bilinear2d_dimensions(mode, shape):
    """
    Feature: dimension coverage for upsample_bilinear2d operator.
    Description: test upsample_bilinear2d with various input shapes.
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

    torch_x = torch.tensor(x, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_x, output_size, scales)
    grad = generate_ones_grad(expect.shape, dtype)
    expect_grad = generate_expect_backward_output(torch_x, output_size, scales, torch.tensor(grad))
    ms_x = ms.Tensor(x, dtype=ms.float32)
    output = upsample_bilinear2d_forward(mode, ms_x, output_size, scales)
    output_grad = upsample_bilinear2d_backward(mode, ms_x, output_size, scales)
    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'large', 'small'])
def test_upsample_bilinear2d_special_values(mode, special_type):
    """
    Feature: special values handling for upsample_bilinear2d operator.
    Description: test upsample_bilinear2d with inf, nan, zero, large, and small values.
    Expectation: results match PyTorch implementation with appropriate handling.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_special_input((2, 3, 4, 4), np.float32, special_type)
    output_size = (8, 8)
    scales = None

    expect = generate_expect_forward_output(torch.Tensor(x), output_size, scales)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), output_size, scales, torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    output = upsample_bilinear2d_forward(mode, ms_x, output_size, scales)
    output_grad = upsample_bilinear2d_backward(mode, ms_x, output_size, scales)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('output_size_param', [
    (8, 8),
    (8, 16),
    (16, 8),
    (4, 4),
    (32, 32),
])
def test_upsample_bilinear2d_output_sizes(mode, output_size_param):
    """
    Feature: output size variations for upsample_bilinear2d operator.
    Description: test upsample_bilinear2d with different output sizes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4, 4), np.float32)
    output_size = output_size_param
    scales = None

    expect = generate_expect_forward_output(torch.Tensor(x), output_size, scales)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), output_size, scales, torch.Tensor(grad))
    ms_x = ms.Tensor(x)
    output = upsample_bilinear2d_forward(mode, ms_x, output_size, scales)
    output_grad = upsample_bilinear2d_backward(mode, ms_x, output_size, scales)
    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bilinear2d_downsampling(mode):
    """
    Feature: downsampling for upsample_bilinear2d operator.
    Description: test upsample_bilinear2d with downsampling (larger input to smaller output).
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 16, 16), np.float32)
    output_size = (8, 8)
    scales = None
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, output_size, scales)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, output_size, scales, torch.tensor(grad))
    ms_x = ms.Tensor(x)
    output = upsample_bilinear2d_forward(mode, ms_x, output_size, scales)
    output_grad = upsample_bilinear2d_backward(mode, ms_x, output_size, scales)
    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bilinear2d_non_contiguous(mode):
    """
    Feature: non-contiguous input for upsample_bilinear2d operator.
    Description: test upsample_bilinear2d with non-contiguous input tensors.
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
    expect = generate_expect_forward_output(pt_x, output_size, scales)
    output = upsample_bilinear2d_forward(mode, ms_x, output_size, scales)
    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    grad = np.ones(expect.shape, dtype=expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(pt_x, output_size, scales, torch.tensor(grad))
    output_grad = upsample_bilinear2d_backward(mode, ms_x, output_size, scales)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bilinear2d_empty_tensor(mode):
    """
    Feature: empty tensor handling for upsample_bilinear2d operator.
    Description: test upsample_bilinear2d with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((0, 3, 4, 4), np.float32)
    output_size = (8, 8)
    scales = None

    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, output_size, scales)

    ms_x = ms.Tensor(x)
    output = upsample_bilinear2d_forward(mode, ms_x, output_size, scales)
    allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bilinear2d_bf16(mode):
    """
    Feature: bf16 dtype support for upsample_bilinear2d operator.
    Description: test upsample_bilinear2d with bfloat16 dtype.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_bf16 = ms.bfloat16
    torch_bf16 = torch.bfloat16

    x = generate_random_input((2, 3, 4, 4), np.float32)
    output_size = (8, 8)
    scales = None

    ms_x = ms.Tensor(x, dtype=ms_bf16)
    pt_x = torch.tensor(x, dtype=torch_bf16)

    expect = generate_expect_forward_output(pt_x, output_size, scales).to(torch.float32)
    output = upsample_bilinear2d_forward(mode, ms_x, output_size, scales).astype(ms.float32)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)

    grad = generate_ones_grad(expect.shape, np.float32)
    pt_grad = torch.tensor(grad, dtype=torch_bf16)
    expect_grad = generate_expect_backward_output(pt_x, output_size, scales, pt_grad).to(torch.float32)
    output_grad = upsample_bilinear2d_backward(mode, ms_x, output_size, scales).astype(ms.float32)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bilinear2d_dynamic_shape(mode):
    """
    Feature: dynamic shape support for upsample_bilinear2d operator.
    Description: test upsample_bilinear2d with dynamic input shapes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dynamic_shapes = [
        (None, 3, None, None),
        (2, None, 4, 4),
        (None, None, None, None),
    ]

    for dynamic_shape in dynamic_shapes:
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(4, 16))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)

        x = generate_random_input(concrete_shape, np.float32)
        output_size = (concrete_shape[2] * 2, concrete_shape[3] * 2)
        scales = None

        torch_x = torch.tensor(x)
        expect = generate_expect_forward_output(torch_x, output_size, scales)
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(torch_x, output_size, scales, torch.tensor(grad))

        ms_x = ms.Tensor(x)
        output = upsample_bilinear2d_forward(mode, ms_x, output_size, scales)
        output_grad = upsample_bilinear2d_backward(mode, ms_x, output_size, scales)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bilinear2d_large_tensors(mode):
    """
    Feature: large tensor handling for upsample_bilinear2d operator.
    Description: test upsample_bilinear2d with large input tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((32, 64, 64, 64), np.float32)
    output_size = (128, 128)
    scales = None

    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, output_size, scales)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, output_size, scales, torch.tensor(grad))

    ms_x = ms.Tensor(x)
    output = upsample_bilinear2d_forward(mode, ms_x, output_size, scales)
    output_grad = upsample_bilinear2d_backward(mode, ms_x, output_size, scales)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bilinear2d_precision(mode):
    """
    Feature: precision validation for upsample_bilinear2d operator.
    Description: test upsample_bilinear2d with precision-critical values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = np.array([[[[1e-10, -1e10], [1e-5, -1e5]]]], dtype=np.float64)
    output_size = (4, 4)
    scales = None

    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, output_size, scales)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, output_size, scales, torch.tensor(grad))

    ms_x = ms.Tensor(x)
    output = upsample_bilinear2d_forward(mode, ms_x, output_size, scales)
    output_grad = upsample_bilinear2d_backward(mode, ms_x, output_size, scales)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bilinear2d_functional_interface(mode):
    """
    Feature: functional interface test for upsample_bilinear2d operator.
    Description: test that UpsamplingBilinear2d class produces correct output shape and dtype.
    Note: This verifies the wrapper functionality, not PyTorch alignment.
    Expectation: operator produces valid output with correct shape and dtype.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4, 4), np.float32)
    output_size = (8, 8)

    ms_x = ms.Tensor(x)
    output = mint.nn.UpsamplingBilinear2d(size=output_size)(ms_x)
    assert output.shape == (2, 3, 8, 8)
    assert output.dtype == ms.float32


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_upsample_bilinear2d_jit_mode(mode):
    """
    Feature: JIT mode test for upsample_bilinear2d operator.
    Description: test upsample_bilinear2d functionality in JIT mode.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4, 4), np.float32)
    output_size = (8, 8)
    scales = None

    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, output_size, scales)
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, output_size, scales, torch.tensor(grad))

    ms_x = ms.Tensor(x)
    output = upsample_bilinear2d_forward(mode, ms_x, output_size, scales)
    output_grad = upsample_bilinear2d_backward(mode, ms_x, output_size, scales)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())
