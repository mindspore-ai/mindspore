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

"""type_as op test case"""
# pylint: disable=unused-variable
import torch
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, vmap
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate test data."""
    if np.issubdtype(dtype, np.complexfloating):
        # For complex types, generate real and imaginary parts
        real_part = np.random.uniform(-10, 10, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-10, 10, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        # For integer types
        return np.random.randint(-100, 100, shape).astype(dtype)
    if np.issubdtype(dtype, np.bool_):
        # For boolean type
        return np.random.choice([True, False], shape).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_expect_forward_output(x, other):
    """Generate test data."""
    return x.type_as(other)


def generate_special_input(shape, dtype, special_type):
    """
    Generate input data with special values for operator testing.
    """
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.inf
        if len(x.flatten()) > 1:
            x.flat[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        if np.issubdtype(dtype, np.integer):
            return np.full(shape, np.iinfo(dtype).max // 2, dtype=dtype)
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    if special_type == "negative":
        if np.issubdtype(dtype, np.integer):
            return np.random.randint(-100, -1, shape).astype(dtype)
        return np.random.uniform(-100, -1, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def type_as_forward_func(x, other):
    """MindSpore forward function wrapper."""
    return x.type_as(other)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_type_as_std(mode):
    """
    Feature: standard forward features.
    Description: test function type_as.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_random_input((2, 3, 4), np.float64)

    torch_x = torch.Tensor(x)
    torch_other = torch.tensor(other)
    expect = generate_expect_forward_output(torch_x, torch_other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        ms_x = ms.Tensor(x)
        ms_other = ms.Tensor(other)
        output = type_as_forward_func(ms_x, ms_other)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        ms_x = ms.Tensor(x)
        ms_other = ms.Tensor(other)
        output = type_as_forward_func(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('input_dtype,target_dtype', [
    (np.float32, np.float64),
    (np.float64, np.float32),
    (np.float32, np.float16),
    (np.float16, np.float32),
    (np.int32, np.int64),
    (np.int64, np.int32),
    (np.int32, np.float32),
    (np.float32, np.int32),
    (np.int64, np.float64),
    (np.float64, np.int64),
    (np.bool_, np.float32),
    (np.float32, np.bool_),
    (np.int32, np.bool_),
    (np.bool_, np.int32),
])
def test_type_as_different_dtypes(mode, input_dtype, target_dtype):
    """
    Feature: TypeAs test with different data type conversions
    Description: Test type_as handling of various dtype conversions
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 3), input_dtype)
    other = generate_random_input((3, 3), target_dtype)

    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.bool_: torch.bool,
    }

    torch_x = torch.tensor(
        x, dtype=torch_dtype_map.get(
            input_dtype, torch.float32))
    torch_other = torch.tensor(
        other, dtype=torch_dtype_map.get(
            target_dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x, torch_other)

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)
    output = type_as_forward_func(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('input_dtype,target_dtype', [
    (np.complex64, np.complex128),
    (np.complex128, np.complex64),
    (np.complex64, np.float32),
    (np.float32, np.complex64),
    (np.complex128, np.float64),
    (np.float64, np.complex128),
])
def test_type_as_complex_dtypes(mode, input_dtype, target_dtype):
    """
    Feature: TypeAs test with complex data types
    Description: Test type_as handling of complex data type conversions
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 3), input_dtype)
    other = generate_random_input((3, 3), target_dtype)

    torch_dtype_map = {
        np.complex64: torch.complex64,
        np.complex128: torch.complex128,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }

    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(input_dtype))
    torch_other = torch.tensor(other, dtype=torch_dtype_map.get(target_dtype))
    expect = generate_expect_forward_output(torch_x, torch_other)

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)
    output = type_as_forward_func(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),
    (1,),
    (5,),
    (3, 4),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 2, 2, 3, 4),
    (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4),
    (2, 1, 2, 1, 2, 2, 3, 4)
])
def test_type_as_dimensions(mode, shape):
    """
    Feature: dimension coverage for type_as operator.
    Description: test type_as with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input(shape, np.float32)
    other = generate_random_input(shape, np.float64)

    torch_x = torch.Tensor(x)
    torch_other = torch.tensor(other)
    expect = generate_expect_forward_output(torch_x, torch_other)

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)
    output = type_as_forward_func(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_type_as_empty_tensor(mode):
    """
    Feature: Empty tensor type_as test
    Description: Test type_as handling of empty tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        other = generate_random_input(shape, np.int32)

        torch_x = torch.Tensor(x)
        torch_other = torch.tensor(other, dtype=torch.int32)
        expect = generate_expect_forward_output(torch_x, torch_other)

        ms_x = ms.Tensor(x)
        ms_other = ms.Tensor(other)
        output = type_as_forward_func(ms_x, ms_other)
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_type_as_vmap(mode, batch_size):
    """
    Feature: vmap support for type_as operator.
    Description: test type_as with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 2, 3), np.float32)
    other = generate_random_input((batch_size, 2, 3), np.int32)

    torch_x = torch.tensor(x)
    torch_other = torch.tensor(other, dtype=torch.int32)
    expect = torch_x.type_as(torch_other)

    def vmap_type_as(input_x, input_other):
        return input_x.type_as(input_other)

    vmap_func = vmap(vmap_type_as, in_axes=(0, 0))
    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)
    output = vmap_func(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_type_as_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test type_as functional interface
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3), np.float32)
    other = generate_random_input((2, 3), np.int64)

    ms_x = ms.tensor(x)
    ms_other = ms.tensor(other)
    pt_x = torch.tensor(x)
    pt_other = torch.tensor(other, dtype=torch.int64)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = ms_x.type_as(ms_other)
    expect = generate_expect_forward_output(pt_x, pt_other)

    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_type_as_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between type_as and torch_cpu computation results
    Expectation: Expect complete consistency with torch_cpu results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_random_input((2, 3, 4), np.float64)

    torch_x = torch.tensor(x)
    torch_other = torch.tensor(other)
    expect = generate_expect_forward_output(torch_x, torch_other)

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)
    output = type_as_forward_func(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_type_as_non_contiguous(mode):
    """
    Feature: non-contiguous input support for type_as operator.
    Description: test type_as with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    other = generate_random_input((2, 3, 4), np.int32)

    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    pt_other_base = torch.tensor(other, dtype=torch.int32)
    pt_other = pt_other_base.transpose(0, 1)

    assert not pt_x.is_contiguous(), "PyTorch tensor x is still contiguous"
    assert not pt_other.is_contiguous(), "PyTorch tensor other is still contiguous"

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    ms_other_base = ms.Tensor(other)
    ms_other = mint.transpose(ms_other_base, 0, 1)

    assert not ms_x.is_contiguous(), "MindSpore tensor x is still contiguous"
    assert not ms_other.is_contiguous(), "MindSpore tensor other is still contiguous"

    expect = generate_expect_forward_output(pt_x, pt_other)
    output = type_as_forward_func(ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_type_as_large_tensors(mode):
    """
    Feature: Large tensor type_as test
    Description: Test type_as handling of large tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((100, 50), dtype)
    other = generate_random_input((100, 50), np.float64)

    ms_x = ms.tensor(x)
    ms_other = ms.tensor(other)
    pt_x = torch.tensor(x)
    pt_other = torch.tensor(other)

    expect_forward = generate_expect_forward_output(pt_x, pt_other)
    ms_forward = type_as_forward_func(ms_x, ms_other)

    allclose_nparray(
        expect_forward.detach().numpy(),
        ms_forward.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', [
    'inf',
    'nan',
    'zero',
    'large',
    'small',
    'negative'
])
def test_type_as_special_values(mode, special_type):
    """
    Feature: special value handling for type_as operator.
    Description: test type_as with inf, nan, zero, large, small, and negative values.
    Expectation: results match PyTorch implementation.
    """
    x = generate_special_input((2, 3, 4), np.float32, special_type)
    other = generate_random_input((2, 3, 4), np.float64)

    torch_x = torch.Tensor(x)
    torch_other = torch.tensor(other)
    expect = generate_expect_forward_output(torch_x, torch_other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        ms_x = ms.Tensor(x)
        ms_other = ms.Tensor(other)
        output = type_as_forward_func(ms_x, ms_other)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        ms_x = ms.Tensor(x)
        ms_other = ms.Tensor(other)
        output = type_as_forward_func(ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_type_as_same_dtype(mode):
    """
    Feature: Same dtype conversion test
    Description: Test type_as when input and target have the same dtype
    Expectation: Expect correct results (should return tensor with same dtype)
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    other = generate_random_input((2, 3, 4), np.float32)

    torch_x = torch.tensor(x)
    torch_other = torch.tensor(other)
    expect = generate_expect_forward_output(torch_x, torch_other)

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)
    output = type_as_forward_func(ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_type_as_broadcast_shapes(mode):
    """
    Feature: Different shape handling for type_as operator.
    Description: test type_as with different input and target shapes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test cases with different shapes
    test_cases = [
        ((2, 3, 4), (1,)),
        ((5,), (2, 3)),
        ((2, 3, 4), (3, 4)),
    ]

    for shape_x, shape_other in test_cases:
        x = generate_random_input(shape_x, np.float32)
        other = generate_random_input(shape_other, np.int32)

        torch_x = torch.tensor(x)
        torch_other = torch.tensor(other, dtype=torch.int32)
        expect = generate_expect_forward_output(torch_x, torch_other)

        ms_x = ms.Tensor(x)
        ms_other = ms.Tensor(other)
        output = type_as_forward_func(ms_x, ms_other)
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_type_as_nan_inf(mode):
    """
    Feature: NaN and Inf values test
    Description: Test type_as handling of NaN and Inf values
    Expectation: Expect correct results
    """
    x = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float32)
    y = np.array([[5.0, 6.0], [np.inf, -np.inf]], dtype=np.float32)
    other = np.array([[1, 2], [3, 4]], dtype=np.int32)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test NaN values
    ms_x = ms.tensor(x)
    ms_other = ms.tensor(other)
    pt_x = torch.tensor(x)
    pt_other = torch.tensor(other, dtype=torch.int32)
    expect_x = generate_expect_forward_output(pt_x, pt_other)
    ms_output_x = type_as_forward_func(ms_x, ms_other)

    allclose_nparray(
        expect_x.detach().numpy(),
        ms_output_x.asnumpy(),
        equal_nan=True)

    # Test Inf values
    ms_y = ms.tensor(y)
    pt_y = torch.tensor(y)
    expect_y = generate_expect_forward_output(pt_y, pt_other)
    ms_output_y = type_as_forward_func(ms_y, ms_other)

    allclose_nparray(
        expect_y.detach().numpy(),
        ms_output_y.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_type_as_precision_loss(mode):
    """
    Feature: Precision loss test during type conversion
    Description: Test type_as behavior when converting to lower precision types
    Expectation: Expect results match PyTorch (including precision loss)
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test float64 to float32 (potential precision loss)
    x = np.array([[1.23456789012345, 2.34567890123456],
                  [3.45678901234567, 4.56789012345678]], dtype=np.float64)
    other = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    torch_x = torch.tensor(x)
    torch_other = torch.tensor(other)
    expect = generate_expect_forward_output(torch_x, torch_other)

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)
    output = type_as_forward_func(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
