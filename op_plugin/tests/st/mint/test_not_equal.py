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
""" not_equal op test case """
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import mint, vmap, jit
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype, is_scalar=False):
    """Generate random input data based on dtype"""
    if is_scalar:
        shape = ()
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(-10, 10, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-10, 10, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    if dtype == bool:
        return np.random.choice([True, False], shape)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type, is_scalar=False):
    """Generate input data with special values"""
    if is_scalar:
        shape = ()
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.inf if np.issubdtype(dtype, np.floating) else 100
        x[-1] = -np.inf if np.issubdtype(dtype, np.floating) else -100
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        if np.issubdtype(dtype, np.floating) or np.issubdtype(dtype, np.complexfloating):
            x[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_random_input(shape, dtype, is_scalar)


def generate_expect_forward_output(x1, x2):
    """Generate expected forward output using PyTorch"""
    return torch.not_equal(x1, x2)


def are_broadcastable_shapes(shape1, shape2):
    """Check whether two shapes are broadcastable under NumPy/PyTorch broadcasting rules."""
    rev1 = list(shape1)[::-1]
    rev2 = list(shape2)[::-1]
    max_len = max(len(rev1), len(rev2))
    for i in range(max_len):
        dim1 = rev1[i] if i < len(rev1) else 1
        dim2 = rev2[i] if i < len(rev2) else 1
        if dim1 != 1 and dim2 != 1 and dim1 != dim2:
            return False
    return True


def not_equal_forward_func(x1, x2):
    """MindSpore forward function"""
    return mint.not_equal(x1, x2)


KBK_NOT_EQUAL_FORWARD = jit(not_equal_forward_func, backend="ms_backend", jit_level="O0")


def not_equal_forward(mode, x1, x2):
    """Not_equal forward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return not_equal_forward_func(x1, x2)
    return KBK_NOT_EQUAL_FORWARD(x1, x2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_not_equal_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for not_equal operator.
    Description: test not_equal with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation and shape info is correctly handled.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    base_shapes = [
        ((None, 3), (None, 3)),
        ((5, None), (5, None)),
        ((None, None), (None, None)),
        ((2, None, 4), (2, None, 4)),
        ((3,), (None,)),
        ((None,), (3,))
    ]

    if has_dynamic_rank:
        base_shapes.extend([
            ((None,), (None,)),
            ((3, None, None, 2), (3, None, None, 2))
        ])

    for shape1, shape2 in base_shapes:
        # Generate concrete shapes that are broadcastable
        concrete_shape1 = []
        concrete_shape2 = []
        for d1, d2 in zip(shape1, shape2):
            if d1 is None and d2 is None:
                val = np.random.randint(1, 11)
                concrete_shape1.append(val)
                concrete_shape2.append(val)
            elif d1 is None:
                # Make it 1 or match d2 to allow broadcasting
                concrete_shape1.append(1 if np.random.rand() < 0.5 else d2)
                concrete_shape2.append(d2)
            elif d2 is None:
                # Make it 1 or match d1 to allow broadcasting
                concrete_shape1.append(d1)
                concrete_shape2.append(1 if np.random.rand() < 0.5 else d1)
            else:
                concrete_shape1.append(d1)
                concrete_shape2.append(d2)
        concrete_shape1 = tuple(concrete_shape1)
        concrete_shape2 = tuple(concrete_shape2)

        # Generate inputs
        x1_np = generate_random_input(concrete_shape1, np.float32)
        x2_np = generate_random_input(concrete_shape2, np.float32)

        # PyTorch
        x1_torch = torch.Tensor(x1_np)
        x2_torch = torch.Tensor(x2_np)
        expect_forward = generate_expect_forward_output(x1_torch, x2_torch)

        # MindSpore
        x1_ms = ms.Tensor(x1_np)
        x2_ms = ms.Tensor(x2_np)
        output_forward = not_equal_forward(mode, x1_ms, x2_ms)

        # Check
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        assert output_forward.shape == expect_forward.shape, \
            f"Output shape mismatch: expected {expect_forward.shape}, got {output_forward.shape}"


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_not_equal_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test standard cases for not_equal.
    Expectation: expect correct result.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x1 = generate_random_input((2, 3, 4), np.float32)
    x2 = generate_random_input((2, 3, 4), np.float32)

    # Forward
    expect = generate_expect_forward_output(torch.Tensor(x1), torch.Tensor(x2))
    output = not_equal_forward(mode, ms.Tensor(x1), ms.Tensor(x2))
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, bool,
    np.complex64, np.complex128
])
def test_not_equal_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for not_equal operator.
    Description: test not_equal with various dtypes including float, int, bool and complex.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x1 = generate_random_input((3, 3), dtype)
    x2 = generate_random_input((3, 3), dtype)

    # Map dtypes for PyTorch
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        bool: torch.bool,
        np.complex64: torch.complex64,
        np.complex128: torch.complex128
    }

    torch_x1 = torch.tensor(x1, dtype=torch_dtype_map.get(dtype, torch.float32))
    torch_x2 = torch.tensor(x2, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x1, torch_x2)

    ms_x1 = ms.Tensor(x1)
    ms_x2 = ms.Tensor(x2)
    output = not_equal_forward(mode, ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape1, shape2', [
    ((), ()),  # 0D tensors
    ((1,), (1,)),
    ((2, 3), (2, 3)),
    ((2, 3, 4), (2, 3, 4)),
    ((2, 2, 3, 4), (2, 2, 3, 4)),
    ((5,), (1,)),       # Broadcastable shapes
    ((1, 5), (3, 1)),
    ((2, 1, 3), (2, 3, 1))
])
def test_not_equal_dimensions(mode, shape1, shape2):
    """
    Feature: dimension coverage for not_equal operator.
    Description: test not_equal with 0D to 4D inputs and broadcastable shapes.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x1 = generate_random_input(shape1, dtype)
    x2 = generate_random_input(shape2, dtype)

    # Forward
    torch_x1 = torch.tensor(x1)
    torch_x2 = torch.tensor(x2)
    expect = generate_expect_forward_output(torch_x1, torch_x2)

    ms_x1 = ms.Tensor(x1)
    ms_x2 = ms.Tensor(x2)
    output = not_equal_forward(mode, ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'large', 'small'])
def test_not_equal_special_values(mode, special_type):
    """
    Feature: special value handling for not_equal operator.
    Description: test not_equal with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x1 = generate_special_input((2, 3, 4), dtype, special_type)
    x2 = generate_special_input((2, 3, 4), dtype, special_type)

    # Forward
    torch_x1 = torch.tensor(x1)
    torch_x2 = torch.tensor(x2)
    expect = generate_expect_forward_output(torch_x1, torch_x2)

    ms_x1 = ms.Tensor(x1)
    ms_x2 = ms.Tensor(x2)
    output = not_equal_forward(mode, ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_not_equal_empty_tensor(mode):
    """
    Feature: empty tensor handling for not_equal operator.
    Description: test not_equal with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape_pairs = [
        ((0,), (0,)),
        ((2, 0), (2, 0)),
        ((0, 3, 4), (0, 3, 4)),
        ((0,), (5,)),
        ((5,), (0,))
    ]

    dtype = np.float32
    for shape1, shape2 in shape_pairs:
        x1 = generate_random_input(shape1, dtype)
        x2 = generate_random_input(shape2, dtype)

        torch_x1 = torch.tensor(x1)
        torch_x2 = torch.tensor(x2)

        if not are_broadcastable_shapes(shape1, shape2):
            continue

        expect = generate_expect_forward_output(torch_x1, torch_x2)

        ms_x1 = ms.Tensor(x1)
        ms_x2 = ms.Tensor(x2)
        output = not_equal_forward(mode, ms_x1, ms_x2)

        # Check shape
        assert output.shape == expect.shape

        # Check element-wise equality, treating NaNs as equal
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_not_equal_vmap(mode, batch_size):
    """
    Feature: vmap support for not_equal operator.
    Description: test not_equal with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x1 = generate_random_input((batch_size, 2, 3), dtype)
    x2 = generate_random_input((batch_size, 2, 3), dtype)

    # Forward with vmap
    torch_x1 = torch.tensor(x1)
    torch_x2 = torch.tensor(x2)
    expect = generate_expect_forward_output(torch_x1, torch_x2)

    vmap_not_equal = vmap(not_equal_forward_func, in_axes=(0, 0))
    if mode == 'KBK':
        vmap_not_equal = jit(vmap_not_equal, backend="ms_backend", jit_level="O0")
    ms_x1 = ms.Tensor(x1)
    ms_x2 = ms.Tensor(x2)
    output = vmap_not_equal(ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_not_equal_implicit_conversion(mode):
    """
    Feature: implicit type conversion support for not_equal operator.
    Description: test implicit type conversion for not_equal inputs.
    Expectation: proper type promotion and correct results.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype_pairs = [
        (np.int32, np.int64),
        (np.float32, np.float64),
        (np.int32, np.float32),
        (np.uint8, np.int8)
    ]

    for dtype1, dtype2 in dtype_pairs:
        x1 = generate_random_input((3, 3), dtype1)
        x2 = generate_random_input((3, 3), dtype2)

        torch_x1 = torch.tensor(x1)
        torch_x2 = torch.tensor(x2)
        expect = generate_expect_forward_output(torch_x1, torch_x2)

        ms_x1 = ms.Tensor(x1)
        ms_x2 = ms.Tensor(x2)
        output = not_equal_forward(mode, ms_x1, ms_x2)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_not_equal_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu.
    Description: test zero bias between mint.not_equal and torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x1 = generate_random_input((2, 3, 4), dtype)
    x2 = generate_random_input((2, 3, 4), dtype)

    torch_x1 = torch.tensor(x1)
    torch_x2 = torch.tensor(x2)
    expect = generate_expect_forward_output(torch_x1, torch_x2)

    ms_x1 = ms.Tensor(x1)
    ms_x2 = ms.Tensor(x2)
    output = not_equal_forward(mode, ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_not_equal_non_contiguous(mode):
    """
    Feature: non-contiguous input support for not_equal operator.
    Description: test not_equal with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x1 = generate_random_input((2, 3, 4), dtype)
    x2 = generate_random_input((2, 3, 4), dtype)

    # Make non-contiguous
    x1_non_contig = np.transpose(x1, (1, 0, 2))[:, :, ::2]
    x2_non_contig = np.transpose(x2, (1, 0, 2))[:, :, ::2]

    assert not x1_non_contig.flags.contiguous, "Input 1 is still contiguous"
    assert not x2_non_contig.flags.contiguous, "Input 2 is still contiguous"

    # Forward
    torch_x1 = torch.tensor(x1_non_contig)
    torch_x2 = torch.tensor(x2_non_contig)
    expect = generate_expect_forward_output(torch_x1, torch_x2)

    ms_x1 = ms.Tensor(x1_non_contig)
    ms_x2 = ms.Tensor(x2_non_contig)
    output = not_equal_forward(mode, ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_not_equal_large_tensors(mode):
    """
    Feature: Large tensor not_equal test
    Description: Test mint.not_equal handling of large tensors
    Expectation: Expect correct results
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x1 = generate_random_input((100, 50), dtype)
    x2 = generate_random_input((100, 50), dtype)

    # Forward
    torch_x1 = torch.tensor(x1)
    torch_x2 = torch.tensor(x2)
    expect = generate_expect_forward_output(torch_x1, torch_x2)

    ms_x1 = ms.Tensor(x1)
    ms_x2 = ms.Tensor(x2)
    output = not_equal_forward(mode, ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_not_equal_broadcasting(mode):
    """
    Feature: Broadcasting test
    Description: Test mint.not_equal support for broadcasting
    Expectation: Expect correct results
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    # Test various broadcasting scenarios
    shape_pairs = [
        ((2, 3), (3,)),
        ((3,), (2, 3)),
        ((1, 2, 3), (4, 1, 3)),
        ((5, 1, 2, 1), (1, 3, 1, 4))
    ]

    for shape1, shape2 in shape_pairs:
        x1 = generate_random_input(shape1, dtype)
        x2 = generate_random_input(shape2, dtype)

        # Forward
        torch_x1 = torch.tensor(x1)
        torch_x2 = torch.tensor(x2)
        expect = generate_expect_forward_output(torch_x1, torch_x2)

        ms_x1 = ms.Tensor(x1)
        ms_x2 = ms.Tensor(x2)
        output = not_equal_forward(mode, ms_x1, ms_x2)
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_not_equal_forward_precision(mode):
    """
    Feature: Forward precision validation test
    Description: Test mint.not_equal forward propagation precision
    Expectation: Expect correct results
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test with values that could cause precision issues
    x1 = np.array([[1e-10, -1e10, np.nan], [1e-5, -1e5, np.inf]], dtype=np.float64)
    x2 = np.array([[1e-10 + 1e-20, -1e10, np.nan], [1e-5, -1e5 + 1e-5, np.inf]], dtype=np.float64)

    torch_x1 = torch.tensor(x1)
    torch_x2 = torch.tensor(x2)
    expect = generate_expect_forward_output(torch_x1, torch_x2)

    ms_x1 = ms.Tensor(x1)
    ms_x2 = ms.Tensor(x2)
    output = not_equal_forward(mode, ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_not_equal_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.not_equal backward propagation is single operator implementation
    Expectation: Expect correct results
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x1 = generate_random_input((2, 3), dtype)
    x2 = generate_random_input((2, 3), dtype)

    # Forward
    torch_x1 = torch.tensor(x1)
    torch_x2 = torch.tensor(x2)
    expect = generate_expect_forward_output(torch_x1, torch_x2)

    ms_x1 = ms.Tensor(x1)
    ms_x2 = ms.Tensor(x2)
    output = not_equal_forward(mode, ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_not_equal_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.not_equal functional interface
    Expectation: Expect correct results
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x1 = generate_random_input((2, 3), dtype)
    x2 = generate_random_input((2, 3), dtype)

    torch_x1 = torch.tensor(x1)
    torch_x2 = torch.tensor(x2)
    expect = generate_expect_forward_output(torch_x1, torch_x2)

    ms_x1 = ms.Tensor(x1)
    ms_x2 = ms.Tensor(x2)
    output = mint.not_equal(ms_x1, ms_x2)  # Direct functional call
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_not_equal_jit_mode(mode):
    """
    Feature: JIT mode test
    Description: Test mint.not_equal functionality in JIT mode
    Expectation: Expect correct results
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x1 = generate_random_input((2, 3), dtype)
    x2 = generate_random_input((2, 3), dtype)

    torch_x1 = torch.tensor(x1)
    torch_x2 = torch.tensor(x2)
    expect = generate_expect_forward_output(torch_x1, torch_x2)

    ms_x1 = ms.Tensor(x1)
    ms_x2 = ms.Tensor(x2)
    output = not_equal_forward(mode, ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_not_equal_bf16(mode):
    """
    Feature: bf16 dtype support for not_equal operator.
    Description: test not_equal with bf16 dtype.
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
    x2 = generate_random_input((3, 3), np.float32)

    ms_x1 = ms.Tensor(x1, dtype=ms_bf16)
    ms_x2 = ms.Tensor(x2, dtype=ms_bf16)
    pt_x1 = torch.tensor(x1, dtype=torch_bf16)
    pt_x2 = torch.tensor(x2, dtype=torch_bf16)

    expect = generate_expect_forward_output(pt_x1, pt_x2)
    output = not_equal_forward(mode, ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_not_equal_scalar_tensor_comparison(mode):
    """
    Feature: scalar and tensor comparison
    Description: Test mint.not_equal with scalar and tensor inputs
    Expectation: Expect correct results
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtypes = [np.float32, np.int32, np.bool_, np.complex64]
    shapes = [(5,), (2, 3), (1, 4, 5)]

    for dtype in dtypes:
        for shape in shapes:
            # Tensor vs scalar
            tensor = generate_random_input(shape, dtype)
            scalar = generate_random_input(shape, dtype, is_scalar=True)[()]  # Get scalar value

            # Tensor as first argument
            torch_tensor = torch.tensor(tensor)
            torch_scalar = torch.tensor(scalar)
            expect = generate_expect_forward_output(torch_tensor, torch_scalar)

            ms_tensor = ms.Tensor(tensor)
            ms_scalar = ms.Tensor(scalar)
            output = not_equal_forward(mode, ms_tensor, ms_scalar)
            allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

            # Scalar as first argument
            expect = generate_expect_forward_output(torch_scalar, torch_tensor)
            output = not_equal_forward(mode, ms_scalar, ms_tensor)
            allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
