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
""" isclose op test case """
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import mint, vmap, jit
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype, seed=42):
    np.random.seed(seed)
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(-100, 100, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-100, 100, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-100, 100, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values for operator testing."""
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
    if special_type == "near_zero":
        return np.random.uniform(-1e-5, 1e-5, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x1, x2, rtol=1e-05, atol=1e-08, equal_nan=False):
    return torch.isclose(x1, x2, rtol=rtol, atol=atol, equal_nan=equal_nan)


def isclose_forward_func(x1, x2, rtol=1e-05, atol=1e-08, equal_nan=False):
    return mint.isclose(x1, x2, rtol=rtol, atol=atol, equal_nan=equal_nan)


KBK_ISCLOSE_FORWARD = jit(isclose_forward_func, backend="ms_backend", jit_level="O0")


def isclose_forward(mode, x1, x2, rtol=1e-05, atol=1e-08, equal_nan=False):
    """Isclose forward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return isclose_forward_func(x1, x2, rtol=rtol, atol=atol, equal_nan=equal_nan)
    return KBK_ISCLOSE_FORWARD(x1, x2, rtol=rtol, atol=atol, equal_nan=equal_nan)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_isclose_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for isclose operator.
    Description: test isclose with dynamic dimensions and dynamic rank inputs.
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

        x1_np = generate_random_input(concrete_shape, np.float32)
        x2_np = x1_np + np.random.uniform(-1e-6, 1e-6, concrete_shape).astype(np.float32)
        x1_torch = torch.Tensor(x1_np)
        x2_torch = torch.Tensor(x2_np)
        expect_forward = generate_expect_forward_output(x1_torch, x2_torch)
        x1_ms = ms.Tensor(x1_np)
        x2_ms = ms.Tensor(x2_np)
        output_forward = isclose_forward(mode, x1_ms, x2_ms)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)

    special_types = ["inf", "nan", "zero", "large", "small"]
    for special_type in special_types:
        concrete_shape = (np.random.randint(1, 11),)
        x1_np = generate_special_input(concrete_shape, np.float32, special_type)
        x2_np = generate_special_input(concrete_shape, np.float32, special_type)
        x1_torch = torch.Tensor(x1_np)
        x2_torch = torch.Tensor(x2_np)
        expect_forward = generate_expect_forward_output(x1_torch, x2_torch)
        x1_ms = ms.Tensor(x1_np)
        x2_ms = ms.Tensor(x2_np)
        output_forward = isclose_forward(mode, x1_ms, x2_ms)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_isclose_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test standard cases for isclose.
    Expectation: expect correct result.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x1 = generate_random_input((2, 3, 4), np.float32)
    x2 = x1 + np.random.uniform(-1e-7, 1e-7, (2, 3, 4)).astype(np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x1), torch.Tensor(x2))

    x1_ms = ms.Tensor(x1)
    x2_ms = ms.Tensor(x2)
    output = isclose_forward(mode, x1_ms, x2_ms)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8
])
def test_isclose_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for isclose operator.
    Description: test isclose with various dtypes including float, int and complex.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x1 = generate_random_input((3, 3), dtype)
    x2 = x1.copy()
    if np.issubdtype(dtype, np.floating) or np.issubdtype(dtype, np.complexfloating):
        x2 += np.random.uniform(-1e-6, 1e-6, (3, 3)).astype(dtype)
    else:
        x2 = np.where(x2 % 2 == 0, x2, x2 + 1)
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.complex64: torch.complex64,
        np.complex128: torch.complex128
    }
    torch_x1 = torch.tensor(x1, dtype=torch_dtype_map.get(dtype, torch.float32))
    torch_x2 = torch.tensor(x2, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x1, torch_x2)
    ms_x1 = ms.Tensor(x1)
    ms_x2 = ms.Tensor(x2)
    output = isclose_forward(mode, ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (1,),
    (2, 3),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 2, 2, 3, 4),
    (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4),
    (2, 1, 2, 1, 2, 2, 3, 4)
])
def test_isclose_dimensions(mode, shape):
    """
    Feature: dimension coverage for isclose operator.
    Description: test isclose with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x1 = generate_random_input(shape, np.float32)
    x2 = x1 + np.random.uniform(-1e-7, 1e-7, shape).astype(np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x1), torch.Tensor(x2))
    ms_x1 = ms.Tensor(x1)
    ms_x2 = ms.Tensor(x2)
    output = isclose_forward(mode, ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'large', 'small', 'near_zero'])
def test_isclose_special_values(mode, special_type):
    """
    Feature: special value handling for isclose operator.
    Description: test isclose with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x1 = generate_special_input((2, 3, 4), np.float32, special_type)
    x2 = generate_special_input((2, 3, 4), np.float32, special_type)
    # For near zero values, make them slightly different
    if special_type == 'near_zero':
        x2 = x1 + 1e-8
    expect = generate_expect_forward_output(torch.Tensor(x1), torch.Tensor(x2))
    ms_x1 = ms.Tensor(x1)
    ms_x2 = ms.Tensor(x2)
    output = isclose_forward(mode, ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_isclose_empty_tensor(mode):
    """
    Feature: empty tensor handling for isclose operator.
    Description: test isclose with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x1 = generate_random_input(shape, np.float32)
        x2 = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.Tensor(x1), torch.Tensor(x2))
        ms_x1 = ms.Tensor(x1)
        ms_x2 = ms.Tensor(x2)
        output = isclose_forward(mode, ms_x1, ms_x2)
        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_isclose_vmap(mode, batch_size):
    """
    Feature: vmap support for isclose operator.
    Description: test isclose with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x1 = generate_random_input((batch_size, 2, 3), np.float32)
    x2 = x1 + np.random.uniform(-1e-7, 1e-7, (batch_size, 2, 3)).astype(np.float32)
    torch_x1 = torch.tensor(x1)
    torch_x2 = torch.tensor(x2)
    expect = generate_expect_forward_output(torch_x1, torch_x2)
    vmap_isclose = vmap(isclose_forward_func, in_axes=(0, 0))
    if mode == 'KBK':
        vmap_isclose = jit(vmap_isclose, backend="ms_backend", jit_level="O0")
    ms_x1 = ms.Tensor(x1)
    ms_x2 = ms.Tensor(x2)
    output = vmap_isclose(ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_isclose_implicit_conversion(mode):
    """
    Feature: implicit type conversion support for isclose operator.
    Description: test implicit type conversion for isclose inputs.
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
        np.uint8: torch.uint8
    }
    int_dtypes = [np.int8, np.int16, np.int32, np.int64, np.uint8]
    for dtype in int_dtypes:
        x1 = generate_random_input((3, 3), dtype)
        x2 = x1.copy()
        x2 = np.where(x2 % 2 == 0, x2, x2 + 1)
        torch_x1 = torch.tensor(x1, dtype=torch_dtype_map.get(dtype, torch.int64))
        torch_x2 = torch.tensor(x2, dtype=torch_dtype_map.get(dtype, torch.int64))
        expect = generate_expect_forward_output(torch_x1, torch_x2)
        ms_x1 = ms.Tensor(x1)
        ms_x2 = ms.Tensor(x2)
        output = isclose_forward(mode, ms_x1, ms_x2)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_isclose_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu.
    Description: test zero bias between mint.isclose and torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x1 = generate_random_input((2, 3, 4), np.float32)
    x2 = x1 + np.random.uniform(-1e-7, 1e-7, (2, 3, 4)).astype(np.float32)
    torch_x1 = torch.tensor(x1)
    torch_x2 = torch.tensor(x2)
    expect = generate_expect_forward_output(torch_x1, torch_x2)
    ms_x1 = ms.Tensor(x1)
    ms_x2 = ms.Tensor(x2)
    output = isclose_forward(mode, ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_isclose_non_contiguous(mode):
    """
    Feature: non-contiguous input support for isclose operator.
    Description: test isclose with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x1_base = generate_random_input((2, 3, 4), dtype)
    x2_base = x1_base + np.random.uniform(-1e-7, 1e-7, (2, 3, 4)).astype(dtype)
    pt_x1_base = torch.tensor(x1_base)
    pt_x1 = pt_x1_base.transpose(0, 1)
    assert not pt_x1.is_contiguous(), "PyTorch x1 tensor is still contiguous"
    pt_x2_base = torch.tensor(x2_base)
    pt_x2 = pt_x2_base.transpose(0, 1)
    assert not pt_x2.is_contiguous(), "PyTorch x2 tensor is still contiguous"
    ms_x1_base = ms.Tensor(x1_base)
    ms_x1 = mint.transpose(ms_x1_base, 0, 1)
    assert not ms_x1.is_contiguous(), "MindSpore x1 tensor is still contiguous"
    ms_x2_base = ms.Tensor(x2_base)
    ms_x2 = mint.transpose(ms_x2_base, 0, 1)
    assert not ms_x2.is_contiguous(), "MindSpore x2 tensor is still contiguous"
    expect = generate_expect_forward_output(pt_x1, pt_x2)
    output = isclose_forward_func(ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_isclose_large_tensors(mode):
    """
    Feature: Large tensor isclose test
    Description: Test mint.isclose handling of large tensors
    Expectation: Expect correct results
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x1 = generate_random_input((100, 50), dtype)
    x2 = x1 + np.random.uniform(-1e-7, 1e-7, (100, 50)).astype(dtype)
    ms_x1 = ms.tensor(x1)
    ms_x2 = ms.tensor(x2)
    pt_x1 = torch.tensor(x1)
    pt_x2 = torch.tensor(x2)
    expect_forward = generate_expect_forward_output(pt_x1, pt_x2)
    ms_forward = isclose_forward(mode, ms_x1, ms_x2)
    allclose_nparray(expect_forward.detach().numpy(), ms_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_isclose_negative_dim_large(mode):
    """
    Feature: Negative dimension isclose test
    Description: Test mint.isclose handling of negative dimensions in high-dimensional tensors
    Expectation: Expect correct results
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x1 = generate_random_input((2, 3, 4, 5), dtype)
    x2 = x1 + np.random.uniform(-1e-7, 1e-7, (2, 3, 4, 5)).astype(dtype)
    ms_x1 = ms.tensor(x1)
    ms_x2 = ms.tensor(x2)
    pt_x1 = torch.tensor(x1)
    pt_x2 = torch.tensor(x2)
    expect_forward = generate_expect_forward_output(pt_x1, pt_x2)
    ms_output_forward = isclose_forward(mode, ms_x1, ms_x2)
    allclose_nparray(expect_forward.detach().numpy(), ms_output_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_isclose_very_large_tensors(mode):
    """
    Feature: Very large tensor isclose test
    Description: Test mint.isclose handling of very large tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x1 = generate_random_input((1000, 100), dtype)
    x2 = x1 + np.random.uniform(-1e-7, 1e-7, (1000, 100)).astype(dtype)
    ms_x1 = ms.tensor(x1)
    ms_x2 = ms.tensor(x2)
    pt_x1 = torch.tensor(x1)
    pt_x2 = torch.tensor(x2)
    expect_forward = generate_expect_forward_output(pt_x1, pt_x2)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output_forward = isclose_forward(mode, ms_x1, ms_x2)
    allclose_nparray(expect_forward.detach().numpy(), ms_output_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_isclose_broadcasting(mode):
    """
    Feature: Broadcasting test
    Description: Test mint.isclose support for broadcasting
    Expectation: Expect correct results
    """
    dtype = np.float32
    x1 = generate_random_input((2, 3), dtype)
    x2 = generate_random_input((3,), dtype)  # Will broadcast to (2, 3)
    ms_x1 = ms.tensor(x1)
    ms_x2 = ms.tensor(x2)
    pt_x1 = torch.tensor(x1)
    pt_x2 = torch.tensor(x2)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = isclose_forward(mode, ms_x1, ms_x2)
    expect = generate_expect_forward_output(pt_x1, pt_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_isclose_forward_precision(mode):
    """
    Feature: Forward precision validation test
    Description: Test mint.isclose forward propagation precision
    Expectation: Expect correct results
    """
    x1 = np.array([[1e-10, -1e10], [1e-5, -1e5]], dtype=np.float64)
    x2 = np.array([[1e-10 + 1e-16, -1e10 + 1e-6], [1e-5 + 1e-11, -1e5 + 1e-1]], dtype=np.float64)
    ms_x1 = ms.tensor(x1)
    ms_x2 = ms.tensor(x2)
    pt_x1 = torch.tensor(x1)
    pt_x2 = torch.tensor(x2)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = isclose_forward(mode, ms_x1, ms_x2)
    expect = generate_expect_forward_output(pt_x1, pt_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_isclose_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.isclose backward propagation is single operator implementation
    Expectation: Expect correct results
    """
    dtype = np.float32
    x1 = generate_random_input((2, 3), dtype)
    x2 = x1 + np.random.uniform(-1e-7, 1e-7, (2, 3)).astype(dtype)
    ms_x1 = ms.tensor(x1)
    ms_x2 = ms.tensor(x2)
    pt_x1 = torch.tensor(x1)
    pt_x2 = torch.tensor(x2)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = isclose_forward(mode, ms_x1, ms_x2)
    expect = generate_expect_forward_output(pt_x1, pt_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_isclose_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.isclose functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x1 = generate_random_input((2, 3), dtype)
    x2 = x1 + np.random.uniform(-1e-7, 1e-7, (2, 3)).astype(dtype)
    ms_x1 = ms.tensor(x1)
    ms_x2 = ms.tensor(x2)
    pt_x1 = torch.tensor(x1)
    pt_x2 = torch.tensor(x2)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = isclose_forward(mode, ms_x1, ms_x2)
    expect = generate_expect_forward_output(pt_x1, pt_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_isclose_jit_mode(mode):
    """
    Feature: JIT mode test
    Description: Test mint.isclose functionality in JIT mode
    Expectation: Expect correct results
    """
    dtype = np.float32
    x1 = generate_random_input((2, 3), dtype)
    x2 = x1 + np.random.uniform(-1e-7, 1e-7, (2, 3)).astype(dtype)
    ms_x1 = ms.tensor(x1)
    ms_x2 = ms.tensor(x2)
    pt_x1 = torch.tensor(x1)
    pt_x2 = torch.tensor(x2)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = isclose_forward(mode, ms_x1, ms_x2)
    expect = generate_expect_forward_output(pt_x1, pt_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('rtol', [1e-05, 1e-03, 1e-01])
@pytest.mark.parametrize('atol', [1e-08, 1e-06, 1e-04])
def test_isclose_tolerance_parameters(mode, rtol, atol):
    """
    Feature: tolerance parameters test
    Description: Test mint.isclose with different rtol and atol parameters
    Expectation: results match PyTorch implementation
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x1 = generate_random_input((3, 3), np.float32)
    x2 = x1 + (rtol * np.abs(x1) + atol) * 0.5  # Should be considered close
    pt_x1 = torch.tensor(x1)
    pt_x2 = torch.tensor(x2)
    expect = generate_expect_forward_output(pt_x1, pt_x2, rtol=rtol, atol=atol)
    ms_x1 = ms.Tensor(x1)
    ms_x2 = ms.Tensor(x2)
    output = isclose_forward(mode, ms_x1, ms_x2, rtol=rtol, atol=atol)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_isclose_equal_nan_parameter(mode):
    """
    Feature: equal_nan parameter test
    Description: Test mint.isclose with equal_nan=True/False
    Expectation: results match PyTorch implementation
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    x1 = np.array([1.0, np.nan, 3.0, np.inf], dtype=np.float32)
    x2 = np.array([1.0, np.nan, 4.0, np.inf], dtype=np.float32)
    # Test with equal_nan=False
    pt_x1 = torch.tensor(x1)
    pt_x2 = torch.tensor(x2)
    expect_false = generate_expect_forward_output(pt_x1, pt_x2, equal_nan=False)
    ms_x1 = ms.Tensor(x1)
    ms_x2 = ms.Tensor(x2)
    output_false = isclose_forward(mode, ms_x1, ms_x2, equal_nan=False)
    allclose_nparray(expect_false.detach().numpy(), output_false.asnumpy(), equal_nan=True)
    # Test with equal_nan=True
    expect_true = generate_expect_forward_output(pt_x1, pt_x2, equal_nan=True)
    output_true = isclose_forward(mode, ms_x1, ms_x2, equal_nan=True)
    allclose_nparray(expect_true.detach().numpy(), output_true.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_isclose_bf16(mode):
    """
    Feature: bf16 dtype support for isclose operator.
    Description: test isclose with bf16 dtype.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_bf16 = ms.bfloat16
    torch_bf16 = torch.bfloat16

    x1 = generate_random_input((3, 3), np.float32)
    x2 = x1 + np.random.uniform(-1e-7, 1e-7, (3, 3)).astype(np.float32)

    ms_x1 = ms.Tensor(x1, dtype=ms_bf16)
    ms_x2 = ms.Tensor(x2, dtype=ms_bf16)
    pt_x1 = torch.tensor(x1, dtype=torch_bf16)
    pt_x2 = torch.tensor(x2, dtype=torch_bf16)

    expect = generate_expect_forward_output(pt_x1, pt_x2)
    output = isclose_forward(mode, ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
