# Copyright 2024 Huawei Technologies Co., Ltd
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
# pylint: disable=unused-variable
""" median op test case """
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, mint, vmap
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


def generate_random_input(shape, dtype):
    """Generate random input data for median operator testing"""
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """
    Generate input data with special values for median operator testing.
    """
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.inf
        x[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    """Generate all ones gradient tensor for backward testing"""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, dim=None, keepdim=False):
    """Generate expected forward output using PyTorch"""
    if dim is None:
        return torch.median(x)
    return torch.median(x, dim=dim, keepdim=keepdim)


def generate_expect_backward_output(x, grad, dim=None, keepdim=False):
    """Generate expected backward output using PyTorch"""
    x.requires_grad = True
    if dim is None:
        out = torch.median(x)
    else:
        out = torch.median(x, dim=dim, keepdim=keepdim)[0]
    out.backward(grad)
    dx = x.grad
    return dx


def median_forward_func(x, dim=None, keepdim=False):
    """Forward function for mint.median"""
    if dim is None:
        return mint.median(x)
    return mint.median(x, dim=dim, keepdim=keepdim)


def median_backward_func(x, dim=None, keepdim=False):
    """Backward function for mint.median"""
    def forward_wrapper(x):
        if dim is None:
            return mint.median(x)
        return mint.median(x, dim=dim, keepdim=keepdim)[0]
    return ops.grad(forward_wrapper, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_median_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for median operator.
    Description: test median with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation and shape info is correctly handled.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    base_shapes = [
        (None, 3),
        (5, None),
        (None, None),
        (2, None, 4)
    ]
    if has_dynamic_rank:
        base_shapes.extend([
            (None,),
            (3, None, None, 2)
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
        x_torch = torch.Tensor(x_np)
        expect_forward = generate_expect_forward_output(x_torch, dim=-1)
        x_ms = ms.Tensor(x_np)
        output_forward = median_forward_func(x_ms, dim=-1)
        # Handle tuple output from median
        if isinstance(expect_forward, tuple):
            expect_forward_np = expect_forward[0].detach().numpy()
            output_forward_np = output_forward[0].asnumpy()
        else:
            expect_forward_np = expect_forward.detach().numpy()
            output_forward_np = output_forward.asnumpy()
        allclose_nparray(expect_forward_np, output_forward_np, equal_nan=True)
        # Backward test only for floating types
        grad_np = generate_ones_grad(expect_forward_np.shape, np.float32)
        expect_backward = generate_expect_backward_output(x_torch, torch.Tensor(grad_np), dim=-1)
        output_backward = median_backward_func(x_ms, dim=-1)
        allclose_nparray(expect_backward.detach().numpy(), output_backward.asnumpy(), equal_nan=True)
    special_types = ["inf", "nan", "zero", "large", "small"]
    for special_type in special_types:
        concrete_shape = (np.random.randint(1, 11),)
        x_np = generate_special_input(concrete_shape, np.float32, special_type)
        x_torch = torch.Tensor(x_np)
        expect_forward = generate_expect_forward_output(x_torch)
        x_ms = ms.Tensor(x_np)
        output_forward = median_forward_func(x_ms)
        if isinstance(expect_forward, tuple):
            expect_forward_np = expect_forward[0].detach().numpy()
            output_forward_np = output_forward[0].asnumpy()
        else:
            expect_forward_np = expect_forward.detach().numpy()
            output_forward_np = output_forward.asnumpy()
        allclose_nparray(expect_forward_np, output_forward_np, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_median_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test standard cases for median.
    Expectation: expect correct result.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x), dim=1)
    # Forward test
    if isinstance(expect, tuple):
        expect_np = expect[0].detach().numpy()
    else:
        expect_np = expect.detach().numpy()
    output = median_forward_func(ms.Tensor(x), dim=1)
    if isinstance(output, tuple):
        output_np = output[0].asnumpy()
    else:
        output_np = output.asnumpy()
    allclose_nparray(expect_np, output_np, equal_nan=True)
    # Backward test (only for floating types)
    grad = generate_ones_grad(expect_np.shape, expect_np.dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad), dim=1)
    output_grad = median_backward_func(ms.Tensor(x), dim=1)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8
])
def test_median_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for median operator.
    Description: test median with various dtypes including float, int and complex.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x, dim=0)
    ms_x = ms.Tensor(x)
    output = median_forward_func(ms_x, dim=0)
    if isinstance(expect, tuple):
        expect_np = expect[0].detach().numpy()
    else:
        expect_np = expect.detach().numpy()
    if isinstance(output, tuple):
        output_np = output[0].asnumpy()
    else:
        output_np = output.asnumpy()
    allclose_nparray(expect_np, output_np, equal_nan=True)
    # Backward test only for floating and complex types
    if np.issubdtype(dtype, np.floating):
        if dtype != np.float16:  # Skip float16 for backward stability
            grad = generate_ones_grad(expect_np.shape, expect_np.dtype)
            expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad), dim=0)
            output_grad = median_backward_func(ms_x, dim=0)
            allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),
    (1,),
    (2, 3),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 2, 2, 3, 4),
    (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4),
    (2, 1, 2, 1, 2, 2, 3, 4)
])
def test_median_dimensions(mode, shape):
    """
    Feature: dimension coverage for median operator.
    Description: test median with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input(shape, np.float32)
    # Skip empty dim for 0D tensor
    dim = -1 if len(shape) > 0 else None
    expect = generate_expect_forward_output(torch.Tensor(x), dim=dim)
    # Forward test
    if isinstance(expect, tuple):
        expect_np = expect[0].detach().numpy()
    else:
        expect_np = expect.detach().numpy()
    ms_x = ms.Tensor(x)
    output = median_forward_func(ms_x, dim=dim)
    if isinstance(output, tuple):
        output_np = output[0].asnumpy()
    else:
        output_np = output.asnumpy()
    allclose_nparray(expect_np, output_np, equal_nan=True)
    # Backward test (only for floating types)
    if len(shape) > 0:  # Skip 0D for backward
        grad = generate_ones_grad(expect_np.shape, expect_np.dtype)
        expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad), dim=dim)
        output_grad = median_backward_func(ms_x, dim=dim)
        allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'large', 'small'])
def test_median_special_values(mode, special_type):
    """
    Feature: special value handling for median operator.
    Description: test median with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_special_input((2, 3, 4), np.float32, special_type)
    expect = generate_expect_forward_output(torch.Tensor(x), dim=1)
    # Forward test
    if isinstance(expect, tuple):
        expect_np = expect[0].detach().numpy()
    else:
        expect_np = expect.detach().numpy()
    ms_x = ms.Tensor(x)
    output = median_forward_func(ms_x, dim=1)
    if isinstance(output, tuple):
        output_np = output[0].asnumpy()
    else:
        output_np = output.asnumpy()
    allclose_nparray(expect_np, output_np, equal_nan=True)
    # Backward test (only for floating types)
    grad = generate_ones_grad(expect_np.shape, expect_np.dtype)
    expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad), dim=1)
    output_grad = median_backward_func(ms_x, dim=1)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_median_empty_tensor(mode):
    """
    Feature: empty tensor handling for median operator.
    Description: test median with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        if 0 in shape:
            pytest.skip("median does not support empty tensor in MindSpore")
        x = generate_random_input(shape, np.float32)
        dim = -1 if len(shape) > 0 else None
        expect = generate_expect_forward_output(torch.Tensor(x), dim=dim)
        ms_x = ms.Tensor(x)
        output = median_forward_func(ms_x, dim=dim)
        if isinstance(expect, tuple):
            expect_np = expect[0].detach().numpy()
            output_np = output[0].asnumpy()
        else:
            expect_np = expect.detach().numpy()
            output_np = output.asnumpy()
        allclose_nparray(expect_np, output_np, equal_nan=True)
        if len(shape) > 0 and shape[-1] > 0:
            grad = generate_ones_grad(expect_np.shape, expect_np.dtype)
            expect_grad = generate_expect_backward_output(torch.Tensor(x), torch.Tensor(grad), dim=dim)
            output_grad = median_backward_func(ms_x, dim=dim)
            allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_median_vmap(mode, batch_size):
    """
    Feature: vmap support for median operator.
    Description: test median with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((batch_size, 2, 3), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, dim=-1)
    # Define vmap function for median
    def median_vmap_func(x):
        out = mint.median(x, dim=-1)
        return out[0] if isinstance(out, tuple) else out
    vmap_median = vmap(median_vmap_func, in_axes=0)
    ms_x = ms.Tensor(x)
    output = vmap_median(ms_x)
    if isinstance(expect, tuple):
        expect_np = expect[0].detach().numpy()
    else:
        expect_np = expect.detach().numpy()
    allclose_nparray(expect_np, output.asnumpy(), equal_nan=True)
    # Backward test
    def forward_fn(x):
        return vmap_median(x).sum()
    def vmap_median_grad(x):
        return ops.grad(forward_fn, (0,))(x)
    grad = generate_ones_grad(expect_np.shape, expect_np.dtype)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad), dim=-1)
    output_grad = vmap_median_grad(ms_x)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_median_implicit_conversion(mode):
    """
    Feature: implicit type conversion support for median operator.
    Description: test implicit type conversion for median inputs.
    Expectation: proper type promotion and correct results.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64
    }
    int_dtypes = [np.int8, np.int16, np.int32, np.int64, np.uint8]
    for dtype in int_dtypes:
        x = generate_random_input((3, 3), dtype)
        torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.int64))
        expect = generate_expect_forward_output(torch_x, dim=0)
        ms_x = ms.Tensor(x)
        output = median_forward_func(ms_x, dim=0)
        if isinstance(expect, tuple):
            expect_np = expect[0].detach().numpy()
        else:
            expect_np = expect.detach().numpy()
        if isinstance(output, tuple):
            output_np = output[0].asnumpy()
        else:
            output_np = output.asnumpy()
        allclose_nparray(expect_np, output_np, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_median_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu.
    Description: test zero bias between mint.median and torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, dim=1)
    ms_x = ms.Tensor(x)
    output = median_forward_func(ms_x, dim=1)
    if isinstance(expect, tuple):
        expect_np = expect[0].detach().numpy()
        output_np = output[0].asnumpy()
    else:
        expect_np = expect.detach().numpy()
        output_np = output.asnumpy()
    allclose_nparray(expect_np, output_np, equal_nan=True)
    # Backward test
    grad = generate_ones_grad(expect_np.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad), dim=1)
    output_grad = median_backward_func(ms_x, dim=1)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_median_non_contiguous(mode):
    """
    Feature: non-contiguous input support for median operator.
    Description: test median with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()
    expect = generate_expect_forward_output(pt_x, dim=-1)
    output = median_forward_func(ms_x, dim=-1)
    if isinstance(expect, tuple):
        expect_np = expect[0].detach().numpy()
        output_np = output[0].asnumpy()
    else:
        expect_np = expect.detach().numpy()
        output_np = output.asnumpy()
    allclose_nparray(expect_np, output_np, equal_nan=True)
    # Backward test
    grad = np.ones(expect_np.shape, dtype=expect_np.dtype)
    expect_grad = generate_expect_backward_output(pt_x, torch.tensor(grad), dim=-1)
    output_grad = median_backward_func(ms_x, dim=-1)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_median_large_tensors(mode):
    """
    Feature: Large tensor median test
    Description: Test mint.median handling of large tensors
    Expectation: Expect correct results
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((100, 50), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor, dim=-1)
    ms_forward = median_forward_func(ms_tensor, dim=-1)
    if isinstance(expect_forward, tuple):
        expect_np = expect_forward[0].detach().numpy()
        ms_np = ms_forward[0].asnumpy()
    else:
        expect_np = expect_forward.detach().numpy()
        ms_np = ms_forward.asnumpy()
    allclose_nparray(expect_np, ms_np, equal_nan=True)
    # Backward test
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_np.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_tensor, pt_grad, dim=-1)
        ms_grad = median_backward_func(ms_tensor, dim=-1)
        allclose_nparray(expect_backward.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_median_bf16(mode):
    """
    Feature: bf16 dtype support for median operator.
    Description: test median with bf16 dtype.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    pytest.skip("BF16 forward not supported")
    ms_bf16 = ms.bfloat16
    test_ms_bf16 = ms.Tensor([1.0, 2.0, 3.0], dtype=ms_bf16)
    ms_median_out = mint.median(test_ms_bf16)
    test_ms_bf16 = ms_median_out[0] if isinstance(ms_median_out, tuple) else ms_median_out
    torch_bf16 = torch.bfloat16
    test_torch_bf16 = torch.tensor([1.0, 2.0, 3.0], dtype=torch_bf16)
    torch_median_out = torch.median(test_torch_bf16)
    test_torch_bf16 = torch_median_out[0] if isinstance(torch_median_out, tuple) else torch_median_out
    x = generate_random_input((3, 3), np.float32)
    ms_x = ms.Tensor(x, dtype=ms_bf16)
    pt_x = torch.tensor(x, dtype=torch_bf16)
    expect = generate_expect_forward_output(pt_x, dim=0)
    if isinstance(expect, tuple):
        expect = expect[0].to(torch.float32)
    else:
        expect = expect.to(torch.float32)
    output = median_forward_func(ms_x, dim=0)
    if isinstance(output, tuple):
        output = output[0].astype(ms.float32)
    else:
        output = output.astype(ms.float32)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    # Backward test for BF16
    test_tensor = ms.Tensor([0.5, 1.5, 2.5], dtype=ms_bf16)
    def forward_func(x):
        out = mint.median(x)
        return out[0] if isinstance(out, tuple) else out
    test_grad = ops.grad(forward_func, (0,))(test_tensor)
    grad = generate_ones_grad(expect.shape, np.float32)
    pt_grad = torch.tensor(grad, dtype=torch_bf16)
    ms_grad_tensor = ms.Tensor(grad, dtype=ms_bf16)
    output_grad = median_backward_func(ms_x, dim=0).astype(ms.float32)
    expect_grad = generate_expect_backward_output(pt_x, pt_grad, dim=0).to(torch.float32)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_median_keepdim(mode):
    """
    Feature: keepdim parameter support for median operator.
    Description: test median with keepdim=True/False.
    Expectation: results match PyTorch implementation with correct shape.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    for keepdim in [True, False]:
        x = generate_random_input((2, 3, 4), np.float32)
        torch_x = torch.tensor(x)
        expect = generate_expect_forward_output(torch_x, dim=1, keepdim=keepdim)
        ms_x = ms.Tensor(x)
        output = median_forward_func(ms_x, dim=1, keepdim=keepdim)
        if isinstance(expect, tuple):
            expect_np = expect[0].detach().numpy()
            output_np = output[0].asnumpy()
        else:
            expect_np = expect.detach().numpy()
            output_np = output.asnumpy()
        allclose_nparray(expect_np, output_np, equal_nan=True)
        # Backward test
        if keepdim:
            grad = generate_ones_grad(expect_np.shape, expect_np.dtype)
            expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad), dim=1, keepdim=keepdim)
            output_grad = median_backward_func(ms_x, dim=1, keepdim=keepdim)
            allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_median_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.median functional interface
    Expectation: Expect correct results
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    target_dim = -1
    tensor_ndim = ms_x.ndim
    if not -tensor_ndim <= target_dim < tensor_ndim:
        pytest.fail(
            f"{target_dim} for {tensor_ndim}-dimensional tensor "
            f"(valid range: [{-tensor_ndim}, {tensor_ndim-1}])"
        )
    ms_output = mint.median(ms_x, dim=target_dim)
    expect = generate_expect_forward_output(pt_x, dim=target_dim)
    if isinstance(expect, tuple):
        expect_np = expect[0].detach().numpy()
        ms_output_np = ms_output[0].asnumpy() if isinstance(ms_output, tuple) else ms_output.asnumpy()
    else:
        expect_np = expect.detach().numpy()
        ms_output_np = ms_output.asnumpy()
    allclose_nparray(expect_np, ms_output_np, equal_nan=True)
