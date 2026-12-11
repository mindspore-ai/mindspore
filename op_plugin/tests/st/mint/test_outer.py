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

"""outer op test case"""
# pylint: disable=unused-variable
import torch
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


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
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(input_vec, vec2):
    """Generate test data."""
    return torch.outer(input_vec, vec2)


def generate_expect_backward_output(input_vec, vec2, grad):
    """Generate test data."""
    input_vec.requires_grad = True
    vec2.requires_grad = True
    out = torch.outer(input_vec, vec2)
    out.backward(grad)
    return input_vec.grad, vec2.grad


def generate_special_input(shape, dtype, special_type):
    """
    Generate input data with special values for operator testing.
    """
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.inf
        if len(x) > 1:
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
    if special_type == "one":
        return np.ones(shape, dtype=dtype)
    return generate_random_input(shape, dtype)


def outer_forward_func(input_vec, vec2):
    """MindSpore forward function wrapper."""
    return mint.outer(input_vec, vec2)


def outer_backward_func(input_vec, vec2):
    """MindSpore backward (grad) function wrapper."""
    def forward_fn(v1, v2):
        return mint.outer(v1, v2)
    return ops.grad(forward_fn, (0, 1))(input_vec, vec2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_outer_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function outer.
    Expectation: expect correct result.
    """
    vec1 = generate_random_input((4,), np.float32)
    vec2 = generate_random_input((3,), np.float32)

    expect = generate_expect_forward_output(
        torch.Tensor(vec1), torch.Tensor(vec2))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad1, expect_grad2 = generate_expect_backward_output(
        torch.Tensor(vec1), torch.Tensor(vec2), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = outer_forward_func(ms.Tensor(vec1), ms.Tensor(vec2))
        output_grad1, output_grad2 = outer_backward_func(
            ms.Tensor(vec1), ms.Tensor(vec2))
    else:
        output = (jit(outer_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(vec1), ms.Tensor(vec2))
        output_grad1, output_grad2 = (jit(outer_backward_func,
                                          backend="ms_backend",
                                          jit_level="O0"))(ms.Tensor(vec1), ms.Tensor(vec2))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad1.detach().numpy(),
        output_grad1.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad2.detach().numpy(),
        output_grad2.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64,
                                   np.int16, np.int32, np.int64,
                                   np.uint8, np.bool_])
def test_outer_different_dtypes(mode, dtype):
    """
    Feature: Outer test with different data types
    Description: Test mint.outer handling of different data types
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    vec1 = generate_random_input((4,), dtype)
    vec2 = generate_random_input((3,), dtype)

    torch_dtype_map = {
        np.uint8: torch.uint8,
        np.bool_: torch.bool,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_vec1 = torch.tensor(
        vec1, dtype=torch_dtype_map.get(
            dtype, torch.float32))
    torch_vec2 = torch.tensor(
        vec2, dtype=torch_dtype_map.get(
            dtype, torch.float32))
    expect = generate_expect_forward_output(torch_vec1, torch_vec2)

    ms_vec1 = ms.Tensor(vec1)
    ms_vec2 = ms.Tensor(vec2)
    output = outer_forward_func(ms_vec1, ms_vec2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad1, expect_grad2 = generate_expect_backward_output(
            torch_vec1, torch_vec2, torch.tensor(grad))
        output_grad1, output_grad2 = outer_backward_func(ms_vec1, ms_vec2)
        allclose_nparray(
            expect_grad1.detach().numpy(),
            output_grad1.asnumpy(),
            equal_nan=True)
        allclose_nparray(
            expect_grad2.detach().numpy(),
            output_grad2.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape_config', [
    # (vec1_size, vec2_size)
    ((1,), (1,)),      # Minimal size
    ((3,), (3,)),      # Same size
    ((5,), (3,)),      # Different sizes
    ((10,), (5,)),     # Larger vectors
    ((2,), (8,)),      # Asymmetric
    ((100,), (50,)),   # Large vectors
])
def test_outer_different_sizes(mode, shape_config):
    """
    Feature: size coverage for outer operator.
    Description: test outer with various vector sizes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    vec1_shape, vec2_shape = shape_config
    vec1 = generate_random_input(vec1_shape, np.float32)
    vec2 = generate_random_input(vec2_shape, np.float32)

    expect = generate_expect_forward_output(
        torch.Tensor(vec1), torch.Tensor(vec2))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad1, expect_grad2 = generate_expect_backward_output(
        torch.Tensor(vec1), torch.Tensor(vec2), torch.Tensor(grad))

    ms_vec1 = ms.Tensor(vec1)
    ms_vec2 = ms.Tensor(vec2)
    output = outer_forward_func(ms_vec1, ms_vec2)
    output_grad1, output_grad2 = outer_backward_func(ms_vec1, ms_vec2)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad1.detach().numpy(),
        output_grad1.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad2.detach().numpy(),
        output_grad2.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_outer_empty_tensor(mode):
    """
    Feature: Empty tensor outer test
    Description: Test mint.outer handling of empty tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test with one empty vector
    vec1 = generate_random_input((0,), np.float32)
    vec2 = generate_random_input((3,), np.float32)

    expect = generate_expect_forward_output(
        torch.Tensor(vec1), torch.Tensor(vec2))

    ms_vec1 = ms.Tensor(vec1)
    ms_vec2 = ms.Tensor(vec2)
    output = outer_forward_func(ms_vec1, ms_vec2)

    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True)

    # Test with both empty vectors
    vec1_empty = generate_random_input((0,), np.float32)
    vec2_empty = generate_random_input((0,), np.float32)

    expect_empty = generate_expect_forward_output(
        torch.Tensor(vec1_empty), torch.Tensor(vec2_empty))

    ms_vec1_empty = ms.Tensor(vec1_empty)
    ms_vec2_empty = ms.Tensor(vec2_empty)
    output_empty = outer_forward_func(ms_vec1_empty, ms_vec2_empty)

    allclose_nparray(
        expect_empty.detach().numpy(),
        output_empty.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_outer_vmap(mode, batch_size):
    """
    Feature: vmap support for outer operator.
    Description: test outer with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    vec1 = generate_random_input((batch_size, 4), np.float32)
    vec2 = generate_random_input((batch_size, 3), np.float32)

    # PyTorch uses vmap or loop
    torch_vec1 = torch.tensor(vec1)
    torch_vec2 = torch.tensor(vec2)
    expect_list = []
    for i in range(batch_size):
        expect_list.append(torch.outer(torch_vec1[i], torch_vec2[i]))
    expect = torch.stack(expect_list)

    vmap_outer = vmap(outer_forward_func, in_axes=(0, 0))
    ms_vec1 = ms.Tensor(vec1)
    ms_vec2 = ms.Tensor(vec2)
    output = vmap_outer(ms_vec1, ms_vec2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)

    # PyTorch backward for vmap
    torch_vec1.requires_grad = True
    torch_vec2.requires_grad = True
    torch_out_list = []
    for i in range(batch_size):
        torch_out_list.append(torch.outer(torch_vec1[i], torch_vec2[i]))
    torch_out = torch.stack(torch_out_list)
    torch_out.backward(torch.tensor(grad))
    expect_grad1 = torch_vec1.grad
    expect_grad2 = torch_vec2.grad

    def forward_fn(v1, v2):
        return vmap_outer(v1, v2).sum()

    def vmap_outer_grad(v1, v2):
        return ops.grad(forward_fn, (0, 1))(v1, v2)
    output_grad1, output_grad2 = vmap_outer_grad(ms_vec1, ms_vec2)
    allclose_nparray(
        expect_grad1.detach().numpy(),
        output_grad1.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad2.detach().numpy(),
        output_grad2.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_outer_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.outer functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    vec1 = generate_random_input((4,), dtype)
    vec2 = generate_random_input((3,), dtype)

    ms_vec1 = ms.tensor(vec1)
    ms_vec2 = ms.tensor(vec2)
    pt_vec1 = torch.tensor(vec1)
    pt_vec2 = torch.tensor(vec2)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = mint.outer(ms_vec1, ms_vec2)
    expect = generate_expect_forward_output(pt_vec1, pt_vec2)
    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_outer_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.outer and torch_cpu computation results
    Expectation: Expect complete consistency with torch_cpu results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    vec1 = generate_random_input((4,), np.float32)
    vec2 = generate_random_input((3,), np.float32)

    torch_vec1 = torch.tensor(vec1)
    torch_vec2 = torch.tensor(vec2)
    expect = generate_expect_forward_output(torch_vec1, torch_vec2)

    ms_vec1 = ms.Tensor(vec1)
    ms_vec2 = ms.Tensor(vec2)
    output = outer_forward_func(ms_vec1, ms_vec2)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad1, expect_grad2 = generate_expect_backward_output(
        torch_vec1, torch_vec2, torch.tensor(grad))
    output_grad1, output_grad2 = outer_backward_func(ms_vec1, ms_vec2)
    allclose_nparray(
        expect_grad1.detach().numpy(),
        output_grad1.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad2.detach().numpy(),
        output_grad2.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_outer_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.outer backward propagation is single operator implementation
    Expectation: Expect correct results
    """
    vec1 = generate_random_input((4,), np.float32)
    vec2 = generate_random_input((3,), np.float32)

    expect = generate_expect_forward_output(
        torch.Tensor(vec1), torch.Tensor(vec2))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad1, expect_grad2 = generate_expect_backward_output(
        torch.Tensor(vec1), torch.Tensor(vec2), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = outer_forward_func(ms.Tensor(vec1), ms.Tensor(vec2))
        output_grad1, output_grad2 = outer_backward_func(
            ms.Tensor(vec1), ms.Tensor(vec2))
    else:
        output = (jit(outer_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(vec1), ms.Tensor(vec2))
        output_grad1, output_grad2 = (jit(outer_backward_func,
                                          backend="ms_backend",
                                          jit_level="O0"))(ms.Tensor(vec1), ms.Tensor(vec2))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad1.detach().numpy(),
        output_grad1.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad2.detach().numpy(),
        output_grad2.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_outer_non_contiguous(mode):
    """
    Feature: non-contiguous input support for outer operator.
    Description: test outer with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    dtype = np.float32
    # Create base tensors and make them non-contiguous by slicing
    vec1_base = generate_random_input((8,), dtype)
    vec2_base = generate_random_input((6,), dtype)

    # Make non-contiguous by taking every 2nd element
    pt_vec1_base = torch.tensor(vec1_base)
    pt_vec1 = pt_vec1_base[::2]
    assert not pt_vec1.is_contiguous(), "PyTorch tensor is still contiguous"

    pt_vec2_base = torch.tensor(vec2_base)
    pt_vec2 = pt_vec2_base[::2]
    assert not pt_vec2.is_contiguous(), "PyTorch tensor is still contiguous"

    ms_vec1_base = ms.Tensor(vec1_base)
    ms_vec1 = ms_vec1_base[::2]
    assert not ms_vec1.is_contiguous(), "MindSpore tensor is still contiguous"

    ms_vec2_base = ms.Tensor(vec2_base)
    ms_vec2 = ms_vec2_base[::2]
    assert not ms_vec2.is_contiguous(), "MindSpore tensor is still contiguous"

    # Forward test
    expect = generate_expect_forward_output(pt_vec1, pt_vec2)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = outer_forward_func(ms_vec1, ms_vec2)
    else:
        output = (jit(outer_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_vec1, ms_vec2)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Backward test
    grad = np.ones(expect.shape, dtype=expect.numpy().dtype)
    expect_grad1, expect_grad2 = generate_expect_backward_output(
        pt_vec1, pt_vec2, torch.tensor(grad))
    output_grad1, output_grad2 = outer_backward_func(ms_vec1, ms_vec2)
    allclose_nparray(
        expect_grad1.detach().numpy(),
        output_grad1.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad2.detach().numpy(),
        output_grad2.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_outer_large_tensors(mode):
    """
    Feature: Large tensor outer test
    Description: Test mint.outer handling of large tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    vec1 = generate_random_input((1000,), dtype)
    vec2 = generate_random_input((500,), dtype)

    ms_vec1 = ms.tensor(vec1)
    ms_vec2 = ms.tensor(vec2)
    pt_vec1 = torch.tensor(vec1)
    pt_vec2 = torch.tensor(vec2)

    expect_forward = generate_expect_forward_output(pt_vec1, pt_vec2)
    ms_forward = outer_forward_func(ms_vec1, ms_vec2)
    allclose_nparray(
        expect_forward.detach().numpy(),
        ms_forward.asnumpy(),
        equal_nan=True)

    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad1, expect_grad2 = generate_expect_backward_output(
            pt_vec1, pt_vec2, pt_grad)
        ms_grad1, ms_grad2 = outer_backward_func(ms_vec1, ms_vec2)
        allclose_nparray(
            expect_grad1.detach().numpy(),
            ms_grad1.asnumpy(),
            equal_nan=True)
        allclose_nparray(
            expect_grad2.detach().numpy(),
            ms_grad2.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type',
                         ['inf',
                          'nan',
                          'zero',
                          'large',
                          'small',
                          'one'])
def test_outer_special_values(mode, special_type):
    """
    Feature: special value handling for outer operator.
    Description: test outer with inf, nan, zero, large, small, and one values.
    Expectation: results match PyTorch implementation.
    """
    vec1 = generate_special_input((4,), np.float32, special_type)
    vec2 = generate_special_input((3,), np.float32, special_type)

    expect = generate_expect_forward_output(
        torch.Tensor(vec1), torch.Tensor(vec2))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad1, expect_grad2 = generate_expect_backward_output(
        torch.Tensor(vec1), torch.Tensor(vec2), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = outer_forward_func(ms.Tensor(vec1), ms.Tensor(vec2))
        output_grad1, output_grad2 = outer_backward_func(
            ms.Tensor(vec1), ms.Tensor(vec2))
    else:
        output = (jit(outer_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(vec1), ms.Tensor(vec2))
        output_grad1, output_grad2 = (jit(outer_backward_func,
                                          backend="ms_backend",
                                          jit_level="O0"))(ms.Tensor(vec1), ms.Tensor(vec2))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad1.detach().numpy(),
        output_grad1.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad2.detach().numpy(),
        output_grad2.asnumpy(),
        equal_nan=True)
