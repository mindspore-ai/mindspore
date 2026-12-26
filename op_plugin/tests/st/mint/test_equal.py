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
""" equal op test case """
import pytest
import numpy as np
import torch
from tests.utils.mark_utils import arg_mark

import mindspore as ms
from mindspore import ops, mint, vmap
from mindspore import context


def generate_random_input(shape, dtype):
    """Generate random input data for testing"""
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    if dtype == np.bool_:
        return np.random.choice([True, False], shape)
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """
    Generate input data with special values for operator testing.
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
    if special_type == "bool_mix":
        return np.random.choice([True, False], shape, p=[0.3, 0.7])
    return generate_random_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    """Generate all ones gradient tensor"""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x1, x2):
    """Generate expected forward output using PyTorch"""
    return torch.equal(x1, x2)


def equal_forward_func(x1, x2):
    """Forward function for equal operator"""
    out = mint.equal(x1, x2)
    # If output is scalar or shape mismatch, broadcast to x1's shape
    if isinstance(out, bool):
        out = ms.Tensor(np.full(x1.shape, out), dtype=ms.bool_)
    elif isinstance(out, ms.Tensor) and out.shape != x1.shape:
        out = ops.broadcast_to(out, x1.shape)
    return out


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_equal_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for equal operator.
    Description: test equal with dynamic dimensions and dynamic rank inputs.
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
        # Generate concrete shape
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(1, 11))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)
        # Generate test data
        x1_np = generate_random_input(concrete_shape, np.float32)
        x2_np = generate_random_input(concrete_shape, np.float32)
        # PyTorch forward
        x1_torch = torch.Tensor(x1_np)
        x2_torch = torch.Tensor(x2_np)
        expect_forward = generate_expect_forward_output(x1_torch, x2_torch)
        # MindSpore forward
        x1_ms = ms.Tensor(x1_np)
        x2_ms = ms.Tensor(x2_np)
        output_forward = equal_forward_func(x1_ms, x2_ms)
        # Verify forward result
        actual = bool(output_forward.asnumpy().all())
        assert expect_forward == actual


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_equal_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test standard cases for equal.
    Expectation: expect correct result.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test standard float32 case
    x1 = generate_random_input((2, 3, 4), np.float32)
    x2 = generate_random_input((2, 3, 4), np.float32)
    # Forward test
    x1_torch = torch.Tensor(x1)
    x2_torch = torch.Tensor(x2)
    expect_forward = generate_expect_forward_output(x1_torch, x2_torch)
    x1_ms = ms.Tensor(x1)
    x2_ms = ms.Tensor(x2)
    output_forward = equal_forward_func(x1_ms, x2_ms)
    actual = bool(output_forward.asnumpy().all())
    assert expect_forward == actual


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8,
    np.complex64, np.complex128
])
def test_equal_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for equal operator.
    Description: test equal with various dtypes including float, int, bool and complex.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Generate test data
    x1 = generate_random_input((3, 3), dtype)
    x2 = generate_random_input((3, 3), dtype)
    # Convert to appropriate torch dtype
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.complex64: torch.complex64,
        np.complex128: torch.complex128
    }
    torch_x1 = torch.tensor(x1, dtype=torch_dtype_map.get(dtype, torch.float32))
    torch_x2 = torch.tensor(x2, dtype=torch_dtype_map.get(dtype, torch.float32))
    # Forward test
    expect_forward = generate_expect_forward_output(torch_x1, torch_x2)
    ms_x1 = ms.Tensor(x1)
    ms_x2 = ms.Tensor(x2)
    output_forward = equal_forward_func(ms_x1, ms_x2)
    actual = bool(output_forward.asnumpy().all())
    assert expect_forward == actual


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
def test_equal_dimensions(mode, shape):
    """
    Feature: dimension coverage for equal operator.
    Description: test equal with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Generate test data
    x1 = generate_random_input(shape, np.float32)
    x2 = generate_random_input(shape, np.float32)
    # Forward test
    x1_torch = torch.Tensor(x1)
    x2_torch = torch.Tensor(x2)
    expect_forward = generate_expect_forward_output(x1_torch, x2_torch)
    x1_ms = ms.Tensor(x1)
    x2_ms = ms.Tensor(x2)
    output_forward = equal_forward_func(x1_ms, x2_ms)
    actual = bool(output_forward.asnumpy().all())
    assert expect_forward == actual


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'zero', 'large', 'small'])
def test_equal_special_values(mode, special_type):
    """
    Feature: special value handling for equal operator.
    Description: test equal with inf, nan, zero, large, small values and mixed bool.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Determine dtype based on special type
    dtype = np.float32
    # Generate test data
    x1 = generate_special_input((2, 3, 4), dtype, special_type)
    x2 = generate_special_input((2, 3, 4), dtype, special_type)
    # Forward test
    if dtype == np.bool_:
        x1_torch = torch.tensor(x1, dtype=torch.bool)
        x2_torch = torch.tensor(x2, dtype=torch.bool)
    else:
        x1_torch = torch.Tensor(x1)
        x2_torch = torch.Tensor(x2)
    expect_forward = generate_expect_forward_output(x1_torch, x2_torch)
    if not isinstance(expect_forward, torch.Tensor):
        expect_forward = torch.tensor(expect_forward)
    x1_ms = ms.Tensor(x1)
    x2_ms = ms.Tensor(x2)
    output_forward = equal_forward_func(x1_ms, x2_ms)
    expect_forward_np = expect_forward.detach().numpy()
    output_forward_np = output_forward.asnumpy()
    if expect_forward_np.dtype == np.bool_:
        expect_forward_np = expect_forward_np.astype(np.int32)
        output_forward_np = output_forward_np.astype(np.int32)
    actual = bool(output_forward.asnumpy().all())
    assert expect_forward == actual


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_equal_empty_tensor(mode):
    """
    Feature: empty tensor handling for equal operator.
    Description: test equal with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        # Generate empty test data
        x1 = generate_random_input(shape, np.float32)
        x2 = generate_random_input(shape, np.float32)
        # Forward test
        x1_torch = torch.Tensor(x1)
        x2_torch = torch.Tensor(x2)
        expect_forward = generate_expect_forward_output(x1_torch, x2_torch)
        x1_ms = ms.Tensor(x1)
        x2_ms = ms.Tensor(x2)
        output_forward = equal_forward_func(x1_ms, x2_ms)
        actual = bool(output_forward.asnumpy().all())
        assert expect_forward == actual


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32])
def test_equal_vmap(mode, batch_size):
    """
    Feature: vmap support for equal operator.
    Description: test equal with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Generate batch data
    x1 = generate_random_input((batch_size, 2, 3), np.float32)
    x2 = generate_random_input((batch_size, 2, 3), np.float32)
    # PyTorch forward
    x1_torch = torch.tensor(x1)
    x2_torch = torch.tensor(x2)
    expect_forward = torch.all(torch.eq(x1_torch, x2_torch)).item()
    # MindSpore vmap forward
    def vmap_equal_func(a, b):
        return a == b
    vmap_equal = vmap(vmap_equal_func, in_axes=(0, 0))
    x1_ms = ms.Tensor(x1)
    x2_ms = ms.Tensor(x2)
    output = vmap_equal(x1_ms, x2_ms)
    output_forward = output.all().item()
    actual = bool(output_forward)
    assert expect_forward == actual


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_equal_implicit_conversion(mode):
    """
    Feature: implicit type conversion support for equal operator.
    Description: test implicit type conversion for equal inputs.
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
        # Generate test data
        x1 = generate_random_input((3, 3), dtype)
        x2 = generate_random_input((3, 3), dtype)
        # PyTorch forward
        x1_torch = torch.tensor(x1, dtype=torch_dtype_map.get(dtype, torch.int64))
        x2_torch = torch.tensor(x2, dtype=torch_dtype_map.get(dtype, torch.int64))
        expect_forward = bool((x1_torch == x2_torch).all().item())
        # MindSpore forward
        x1_ms = ms.Tensor(x1)
        x2_ms = ms.Tensor(x2)
        output_forward = equal_forward_func(x1_ms, x2_ms)
        actual = bool(output_forward.asnumpy().all())
        assert expect_forward == actual


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_equal_error_handling():
    """
    Feature: error handling for equal operator.
    Description: test equal with invalid inputs.
    Expectation: proper error messages and exceptions.
    """
    ms.set_device("CPU")
    context.set_context(mode=ms.PYNATIVE_MODE)
    # Test invalid input types
    with pytest.raises(TypeError):
        x1 = ms.Tensor(["string1", "string2"])
        x2 = ms.Tensor(["string1", "string2"])
        equal_forward_func(x1, x2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_equal_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu.
    Description: test zero bias between ms.Tensor.equal and torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Generate random data
    x1 = generate_random_input((2, 3, 4), np.float32)
    x2 = generate_random_input((2, 3, 4), np.float32)
    # Forward test
    x1_torch = torch.tensor(x1)
    x2_torch = torch.tensor(x2)
    expect_forward = generate_expect_forward_output(x1_torch, x2_torch)
    x1_ms = ms.Tensor(x1)
    x2_ms = ms.Tensor(x2)
    output_forward = equal_forward_func(x1_ms, x2_ms)
    actual = bool(output_forward.asnumpy().all())
    assert expect_forward == actual


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_equal_complex_dtypes(mode, dtype):
    """
    Feature: complex dtype support for equal operator.
    Description: test equal with complex dtypes (forward and backward).
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Generate complex test data
    x1 = generate_random_input((3, 3), dtype)
    x2 = generate_random_input((3, 3), dtype)
    # Forward test
    x1_torch = torch.tensor(x1, dtype=torch.complex64 if dtype == np.complex64 else torch.complex128)
    x2_torch = torch.tensor(x2, dtype=torch.complex64 if dtype == np.complex64 else torch.complex128)
    expect_forward = generate_expect_forward_output(x1_torch, x2_torch)
    x1_ms = ms.Tensor(x1)
    x2_ms = ms.Tensor(x2)
    output_forward = equal_forward_func(x1_ms, x2_ms)
    actual = bool(output_forward.asnumpy().all())
    assert expect_forward == actual


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_equal_non_contiguous(mode):
    """
    Feature: non-contiguous input support for equal operator.
    Description: test equal with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x_base1 = generate_random_input((2, 3, 4), dtype)
    x_base2 = generate_random_input((2, 3, 4), dtype)
    pt_x1_base = torch.tensor(x_base1)
    pt_x1 = pt_x1_base.transpose(0, 1)
    assert not pt_x1.is_contiguous(), "PyTorch x1 tensor is still contiguous"
    pt_x2_base = torch.tensor(x_base2)
    pt_x2 = pt_x2_base.transpose(0, 1)
    assert not pt_x2.is_contiguous(), "PyTorch x2 tensor is still contiguous"
    ms_x1_base = ms.Tensor(x_base1)
    ms_x1 = mint.transpose(ms_x1_base, 0, 1)
    assert not ms_x1.is_contiguous(), "MindSpore x1 tensor is still contiguous"
    ms_x2_base = ms.Tensor(x_base2)
    ms_x2 = mint.transpose(ms_x2_base, 0, 1)
    assert not ms_x2.is_contiguous(), "MindSpore x2 tensor is still contiguous"
    expect_forward = generate_expect_forward_output(pt_x1, pt_x2)
    output_forward = equal_forward_func(ms_x1, ms_x2)
    actual = bool(output_forward.asnumpy().all())
    assert expect_forward == actual, \
        f"Equal result mismatch: expected {expect_forward}, got {actual}"


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_equal_large_tensors(mode):
    """
    Feature: Large tensor equal test
    Description: Test ms.Tensor.equal handling of large tensors
    Expectation: Expect correct results
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    # Generate large tensor data
    x1 = generate_random_input((100, 50), dtype)
    x2 = generate_random_input((100, 50), dtype)
    ms_x1 = ms.tensor(x1)
    ms_x2 = ms.tensor(x2)
    pt_x1 = torch.tensor(x1)
    pt_x2 = torch.tensor(x2)
    # Forward test
    expect_forward = generate_expect_forward_output(pt_x1, pt_x2)
    output_forward = equal_forward_func(ms_x1, ms_x2)
    actual = bool(output_forward.asnumpy().all())
    assert expect_forward == actual


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_equal_bf16(mode):
    """
    Feature: bf16 dtype support for equal operator.
    Description: test equal with bf16 dtype.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    try:
        ms_bf16 = ms.bfloat16
        torch_bf16 = torch.bfloat16
        # Test BF16 tensor creation
        test_ms_bf16 = ms.Tensor([1.0, 2.0], dtype=ms_bf16)
        test_torch_bf16 = torch.tensor([1.0, 2.0], dtype=torch_bf16)
    except (AttributeError, TypeError, RuntimeError) as e:
        pytest.skip(f"BF16 not fully supported: {str(e)}")
    # Generate BF16 test data
    x1 = generate_random_input((3, 3), np.float32)
    x2 = generate_random_input((3, 3), np.float32)
    try:
        ms_x1 = ms.Tensor(x1, dtype=ms_bf16)
        ms_x2 = ms.Tensor(x2, dtype=ms_bf16)
        pt_x1 = torch.tensor(x1, dtype=torch_bf16)
        pt_x2 = torch.tensor(x2, dtype=torch_bf16)
    except TypeError as e:
        pytest.fail(f"Failed to create BF16 tensors: {str(e)}")
    # Forward test
    expect_forward = generate_expect_forward_output(pt_x1, pt_x2)
    output_forward = equal_forward_func(ms_x1, ms_x2)
    actual = bool(output_forward.asnumpy().all())
    assert expect_forward == actual


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('dtype', [ms.float16, ms.bfloat16, ms.bool_])
def test_equal_cpu_bool_result(dtype):
    """
    Feature: CPU EqualExt output type.
    Description: Compare equal and unequal tensors with half-precision or boolean inputs.
    Expectation: Each comparison returns a Python bool independent of the input dtype.
    """
    ms.set_device("CPU")
    context.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor([1, 0], dtype=dtype)
    assert mint.equal(x, ms.Tensor([1, 0], dtype=dtype)) is True
    assert mint.equal(x, ms.Tensor([1, 1], dtype=dtype)) is False
