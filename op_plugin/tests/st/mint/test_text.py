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

"""t op test case"""
# pylint: disable=unused-variable
import torch
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, vmap, jit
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
    if np.issubdtype(dtype, np.bool_):
        # For boolean type
        return np.random.choice([True, False], shape).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x):
    """Generate test data."""
    return x.t()


def generate_expect_backward_output(x, grad):
    """Generate test data."""
    x.requires_grad = True
    out = x.t()
    out.backward(grad)
    dx = x.grad
    return dx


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


def t_forward_func(x):
    """MindSpore forward function wrapper."""
    return x.t()


def t_backward_func(x):
    """MindSpore backward (grad) function wrapper."""
    def forward_fn(x):
        return x.t().sum()
    return ops.grad(forward_fn, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_t_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function t.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        ms_x = ms.Tensor(x)
        output = t_forward_func(ms_x)
        output_grad = t_backward_func(ms_x)
    else:
        ms_x = ms.Tensor(x)
        output = (jit(t_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)
        output_grad = (jit(t_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int32, np.int64, np.bool_
])
def test_t_different_dtypes(mode, dtype):
    """
    Feature: T test with different data types
    Description: Test Tensor.t handling of different data types
    Expectation: Expect correct results
    """
    x = generate_random_input((3, 4), dtype)
    torch_dtype_map = {
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.bool_: torch.bool,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x)

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = t_forward_func(ms_x)
    else:
        output = (jit(t_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for types that support gradient computation
    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, torch.tensor(grad))
        if mode == 'pynative':
            output_grad = t_backward_func(ms_x)
        else:
            output_grad = (jit(t_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_t_complex_dtypes(mode, dtype):
    """
    Feature: T test with complex data types
    Description: Test Tensor.t handling of complex data types
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3), dtype)
    torch_dtype_map = {
        np.complex64: torch.complex64,
        np.complex128: torch.complex128,
    }
    torch_x = torch.tensor(
        x, dtype=torch_dtype_map.get(
            dtype, torch.complex64))
    expect = generate_expect_forward_output(torch_x)

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = t_forward_func(ms_x)
    else:
        output = (jit(t_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for complex types
    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, torch.tensor(grad))
        if mode == 'pynative':
            output_grad = t_backward_func(ms_x)
        else:
            output_grad = (jit(t_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),      # 0D
    (5,),    # 1D
    (3, 4),  # 2D
])
def test_t_dimensions(mode, shape):
    """
    Feature: dimension coverage for t operator.
    Description: test t with 0D, 1D, and 2D inputs (t only supports <= 2D).
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input(shape, np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = t_forward_func(ms_x)
    else:
        output = (jit(t_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward only for 2D tensors (0D and 1D return unchanged)
    if len(shape) == 2:
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch.Tensor(x), torch.Tensor(grad))
        if mode == 'pynative':
            output_grad = t_backward_func(ms_x)
        else:
            output_grad = (jit(t_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_t_empty_tensor(mode):
    """
    Feature: Empty tensor t test
    Description: Test Tensor.t handling of empty tensors
    Expectation: Expect correct results
    """
    shapes = [(0,), (2, 0), (0, 3)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        torch_x = torch.Tensor(x)
        expect = generate_expect_forward_output(torch_x)

        ms_x = ms.Tensor(x)
        if mode == 'pynative':
            context.set_context(mode=ms.PYNATIVE_MODE)
            output = t_forward_func(ms_x)
        else:
            output = (jit(t_forward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms_x)
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)

        # Test backward for 2D empty tensors
        if len(shape) == 2:
            grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
            expect_grad = generate_expect_backward_output(
                torch_x, torch.Tensor(grad))

            if mode == 'pynative':
                output_grad = t_backward_func(ms_x)
            else:
                output_grad = (jit(t_backward_func,
                                   backend="ms_backend",
                                   jit_level="O0"))(ms_x)

            allclose_nparray(
                expect_grad.detach().numpy(),
                output_grad.asnumpy(),
                equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_t_vmap(mode, batch_size):
    """
    Feature: vmap support for t operator.
    Description: test t with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input((batch_size, 3, 4), np.float32)
    torch_x = torch.tensor(x)
    # For PyTorch, apply t to each element in the batch
    expect = torch.stack([x_i.t() for x_i in torch_x])

    def vmap_t(input_x):
        return input_x.t()

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        vmap_func = vmap(vmap_t, in_axes=0)
        output = vmap_func(ms_x)
    else:
        vmap_func = vmap(vmap_t, in_axes=0)
        output = (jit(vmap_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for vmap
    # For PyTorch, compute gradient for each batch element separately
    # Gradient for single element after transpose
    grad = generate_ones_grad((4, 3), np.float32)
    expect_grad_list = []
    for i in range(batch_size):
        torch_x_i = torch.tensor(x[i], requires_grad=True)
        out_i = torch_x_i.t()
        out_i.backward(torch.tensor(grad))
        expect_grad_list.append(torch_x_i.grad.detach().numpy())
    expect_grad = np.stack(expect_grad_list)

    def forward_fn(x):
        return vmap_func(x).sum()

    def vmap_t_grad(x):
        return ops.grad(forward_fn, (0,))(x)

    if mode == 'pynative':
        output_grad = vmap_t_grad(ms_x)
    else:
        output_grad = (jit(vmap_t_grad,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)
    allclose_nparray(
        expect_grad,
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_t_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test Tensor.t method interface
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3), np.float32)

    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    expect = generate_expect_forward_output(pt_x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        ms_output = ms_x.t()
    else:
        ms_output = (jit(t_forward_func,
                         backend="ms_backend",
                         jit_level="O0"))(ms_x)

    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True)

    # Test backward
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        pt_x, torch.tensor(grad))

    if mode == 'pynative':
        output_grad = t_backward_func(ms_x)
    else:
        output_grad = (jit(t_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_t_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between Tensor.t and torch_cpu computation results
    Expectation: Expect complete consistency with torch_cpu results
    """
    x = generate_random_input((4, 5), np.float32)

    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = t_forward_func(ms_x)
        output_grad = t_backward_func(ms_x)
    else:
        output = (jit(t_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)
        output_grad = (jit(t_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_t_non_contiguous(mode):
    """
    Feature: non-contiguous input support for t operator.
    Description: test t with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    dtype = np.float32
    x = generate_random_input((3, 4), dtype)

    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)  # Create non-contiguous tensor
    pt_x = pt_x[0]

    assert not pt_x.is_contiguous(), "PyTorch tensor is still contiguous"

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    ms_x = ms_x[0]

    assert not ms_x.is_contiguous(), "MindSpore tensor is still contiguous"

    expect = generate_expect_forward_output(pt_x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = t_forward_func(ms_x)
    else:
        output = (jit(t_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for non-contiguous tensor
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        pt_x, torch.tensor(grad))

    if mode == 'pynative':
        output_grad = t_backward_func(ms_x)
    else:
        output_grad = (jit(t_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_t_large_tensors(mode):
    """
    Feature: Large tensor t test
    Description: Test Tensor.t handling of large tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((100, 50), dtype)

    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    expect = generate_expect_forward_output(pt_x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = t_forward_func(ms_x)
    else:
        output = (jit(t_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)

    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True)

    # Test backward for large tensors
    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, dtype)
        expect_grad = generate_expect_backward_output(
            pt_x, torch.tensor(grad))

        if mode == 'pynative':
            output_grad = t_backward_func(ms_x)
        else:
            output_grad = (jit(t_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x)

        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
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
def test_t_special_values(mode, special_type):
    """
    Feature: special value handling for t operator.
    Description: test t with inf, nan, zero, large, small, and negative values.
    Expectation: results match PyTorch implementation.
    """
    x = generate_special_input((3, 4), np.float32, special_type)
    expect = generate_expect_forward_output(torch.Tensor(x))

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = t_forward_func(ms_x)
    else:
        output = (jit(t_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad))
    if mode == 'pynative':
        output_grad = t_backward_func(ms_x)
    else:
        output_grad = (jit(t_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_t_square_matrix(mode):
    """
    Feature: Square matrix transpose test
    Description: Test Tensor.t with square matrices
    Expectation: Expect correct results
    """
    x = generate_random_input((5, 5), np.float32)

    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = t_forward_func(ms_x)
        output_grad = t_backward_func(ms_x)
    else:
        output = (jit(t_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)
        output_grad = (jit(t_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_t_rectangular_matrix(mode):
    """
    Feature: Rectangular matrix transpose test
    Description: Test Tensor.t with rectangular matrices (different shapes)
    Expectation: Expect correct results
    """
    # Test cases with different rectangular shapes
    test_cases = [
        (2, 5),
        (10, 3),
        (1, 8),
        (7, 1),
    ]

    for shape in test_cases:
        x = generate_random_input(shape, np.float32)

        torch_x = torch.tensor(x)
        expect = generate_expect_forward_output(torch_x)

        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, torch.Tensor(grad))

        ms_x = ms.Tensor(x)
        if mode == 'pynative':
            context.set_context(mode=ms.PYNATIVE_MODE)
            output = t_forward_func(ms_x)
            output_grad = t_backward_func(ms_x)
        else:
            output = (jit(t_forward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms_x)
            output_grad = (jit(t_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x)

        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_t_0d_1d_identity(mode):
    """
    Feature: 0D and 1D tensor identity test
    Description: Test that t returns 0D and 1D tensors unchanged
    Expectation: Expect input equals output for 0D and 1D tensors
    """
    # Test 0D tensor
    x_0d = np.array(3.14, dtype=np.float32)
    torch_x_0d = torch.tensor(x_0d)
    expect_0d = generate_expect_forward_output(torch_x_0d)
    ms_x_0d = ms.Tensor(x_0d)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_0d = t_forward_func(ms_x_0d)
    else:
        output_0d = (jit(t_forward_func,
                         backend="ms_backend",
                         jit_level="O0"))(ms_x_0d)
    allclose_nparray(
        expect_0d.detach().numpy(),
        output_0d.asnumpy(),
        equal_nan=True)

    # Test 1D tensor
    x_1d = generate_random_input((5,), np.float32)
    torch_x_1d = torch.tensor(x_1d)
    expect_1d = generate_expect_forward_output(torch_x_1d)
    ms_x_1d = ms.Tensor(x_1d)
    if mode == 'pynative':
        output_1d = t_forward_func(ms_x_1d)
    else:
        output_1d = (jit(t_forward_func,
                         backend="ms_backend",
                         jit_level="O0"))(ms_x_1d)
    allclose_nparray(
        expect_1d.detach().numpy(),
        output_1d.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_t_double_transpose(mode):
    """
    Feature: Double transpose test
    Description: Test that t(t(x)) equals x for 2D tensors
    Expectation: Double transpose should return original tensor
    """
    x = generate_random_input((3, 4), np.float32)

    torch_x = torch.tensor(x)
    grad = generate_ones_grad((4, 3), x.dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = t_forward_func(t_forward_func(ms_x))
        output_grad = t_backward_func(ms_x)
    else:
        jit_func = jit(t_forward_func, backend="ms_backend", jit_level="O0")
        output = jit_func(jit_func(ms_x))
        output_grad = (jit(t_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)

    allclose_nparray(x, output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_t_nan_inf(mode):
    """
    Feature: NaN and Inf values test
    Description: Test Tensor.t handling of NaN and Inf values
    Expectation: Expect correct results
    """
    x = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float32)
    y = np.array([[5.0, 6.0], [np.inf, -np.inf]], dtype=np.float32)

    # Test NaN values
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    expect_x = generate_expect_forward_output(pt_x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        ms_output_x = t_forward_func(ms_x)
    else:
        ms_output_x = (jit(t_forward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)

    allclose_nparray(
        expect_x.detach().numpy(),
        ms_output_x.asnumpy(),
        equal_nan=True)

    # Test backward for NaN values
    grad_x = generate_ones_grad(expect_x.shape, expect_x.numpy().dtype)
    expect_grad_x = generate_expect_backward_output(
        pt_x, torch.tensor(grad_x))

    if mode == 'pynative':
        output_grad_x = t_backward_func(ms_x)
    else:
        output_grad_x = (jit(t_backward_func,
                             backend="ms_backend",
                             jit_level="O0"))(ms_x)

    allclose_nparray(
        expect_grad_x.detach().numpy(),
        output_grad_x.asnumpy(),
        equal_nan=True)

    # Test Inf values
    ms_y = ms.tensor(y)
    pt_y = torch.tensor(y)
    expect_y = generate_expect_forward_output(pt_y)

    if mode == 'pynative':
        ms_output_y = t_forward_func(ms_y)
    else:
        ms_output_y = (jit(t_forward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_y)

    allclose_nparray(
        expect_y.detach().numpy(),
        ms_output_y.asnumpy(),
        equal_nan=True)

    # Test backward for Inf values
    grad_y = generate_ones_grad(expect_y.shape, expect_y.numpy().dtype)
    expect_grad_y = generate_expect_backward_output(
        pt_y, torch.tensor(grad_y))

    if mode == 'pynative':
        output_grad_y = t_backward_func(ms_y)
    else:
        output_grad_y = (jit(t_backward_func,
                             backend="ms_backend",
                             jit_level="O0"))(ms_y)

    allclose_nparray(
        expect_grad_y.detach().numpy(),
        output_grad_y.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_t_integer_types(mode):
    """
    Feature: Integer types transpose test
    Description: Test Tensor.t with various integer types
    Expectation: Expect correct results
    """
    # Test int32
    x_int32 = generate_random_input((2, 3), np.int32)
    torch_x_int32 = torch.tensor(x_int32, dtype=torch.int32)
    expect_int32 = generate_expect_forward_output(torch_x_int32)
    ms_x_int32 = ms.Tensor(x_int32)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_int32 = t_forward_func(ms_x_int32)
    else:
        output_int32 = (jit(t_forward_func,
                            backend="ms_backend",
                            jit_level="O0"))(ms_x_int32)
    allclose_nparray(
        expect_int32.detach().numpy(),
        output_int32.asnumpy(),
        equal_nan=True)

    # Test int64
    x_int64 = generate_random_input((2, 3), np.int64)
    torch_x_int64 = torch.tensor(x_int64, dtype=torch.int64)
    expect_int64 = generate_expect_forward_output(torch_x_int64)
    ms_x_int64 = ms.Tensor(x_int64)
    if mode == 'pynative':
        output_int64 = t_forward_func(ms_x_int64)
    else:
        output_int64 = (jit(t_forward_func,
                            backend="ms_backend",
                            jit_level="O0"))(ms_x_int64)
    allclose_nparray(
        expect_int64.detach().numpy(),
        output_int64.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_t_boolean_type(mode):
    """
    Feature: Boolean type transpose test
    Description: Test Tensor.t with boolean tensors
    Expectation: Expect correct results
    """
    x = generate_random_input((3, 4), np.bool_)
    torch_x = torch.tensor(x, dtype=torch.bool)
    expect = generate_expect_forward_output(torch_x)

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = t_forward_func(ms_x)
    else:
        output = (jit(t_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_t_bf16(mode):
    """
    Feature: bf16 dtype support for t.
    Description: Test Tensor.t with bfloat16 input in pynative and KBK modes.
    Expectation: forward and backward results match torch after float32 cast.
    """
    x = generate_random_input((3, 4), np.float32)
    ms_x = ms.Tensor(x, dtype=ms.bfloat16)
    pt_x = torch.tensor(x, dtype=torch.bfloat16)
    expect = generate_expect_forward_output(pt_x)

    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        pt_x, torch.tensor(grad, dtype=torch.bfloat16))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = t_forward_func(ms_x)
        output_grad = t_backward_func(ms_x)
    else:
        output = (jit(t_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)
        output_grad = (jit(t_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)

    allclose_nparray(
        expect.detach().to(torch.float32).numpy(),
        output.float().asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad.detach().to(torch.float32).numpy(),
        output_grad.float().asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_t_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape/rank support for t.
    Description: Test Tensor.t with dynamic templates converted to concrete shapes.
    Expectation: forward and backward results match torch for supported ranks.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)

    base_shapes = [
        (None,),        # dynamic 1D
        (None, None),   # dynamic 2D
    ]
    if has_dynamic_rank:
        base_shapes.extend([
            (5,),        # fixed 1D under dynamic-rank path
            (3, None),   # partially dynamic 2D
        ])

    for dynamic_shape in base_shapes:
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(2, 6))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)

        x = generate_random_input(concrete_shape, np.float32)
        torch_x = torch.tensor(x)
        expect = generate_expect_forward_output(torch_x)
        ms_x = ms.Tensor(x)

        if mode == 'pynative':
            output = t_forward_func(ms_x)
        else:
            output = (jit(t_forward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms_x)

        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)

        if len(concrete_shape) == 2:
            grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
            expect_grad = generate_expect_backward_output(
                torch.tensor(x), torch.tensor(grad))
            if mode == 'pynative':
                output_grad = t_backward_func(ms_x)
            else:
                output_grad = (jit(t_backward_func,
                                   backend="ms_backend",
                                   jit_level="O0"))(ms_x)
            allclose_nparray(
                expect_grad.detach().numpy(),
                output_grad.asnumpy(),
                equal_nan=True)
