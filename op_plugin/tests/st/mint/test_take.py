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

"""take op test case"""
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
    if np.issubdtype(dtype, np.bool_):
        # For boolean type
        return np.random.choice([True, False], shape).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_random_indices(input_shape, num_indices, dtype=np.int64):
    """Generate random indices for take operation."""
    total_elements = np.prod(input_shape)
    indices = np.random.randint(
        0, total_elements, size=num_indices).astype(dtype)
    return indices


def generate_ones_grad(shape, dtype):
    """Generate gradient tensor filled with ones."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, indices):
    """Generate expected forward output using PyTorch."""
    return torch.take(x, indices)


def generate_expect_backward_output(x, indices, grad):
    """Generate expected backward output using PyTorch."""
    x.requires_grad = True
    out = torch.take(x, indices)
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


def take_forward_func(input_tensor, indices):
    """MindSpore forward function wrapper."""
    return mint.take(input_tensor, indices)


def take_backward_func(input_tensor, indices):
    """MindSpore backward (grad) function wrapper."""
    def forward_fn(x):
        return mint.take(x, indices).sum()
    return ops.grad(forward_fn, (0,))(input_tensor)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_take_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function take.
    Expectation: expect correct result.
    """
    x = generate_random_input((3, 4), np.float32)
    indices = generate_random_indices((3, 4), 5, np.int64)

    torch_x = torch.tensor(x)
    torch_indices = torch.tensor(indices)
    expect = generate_expect_forward_output(torch_x, torch_indices)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, torch_indices, torch.tensor(grad))

    ms_x = ms.Tensor(x)
    ms_indices = ms.Tensor(indices)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = take_forward_func(ms_x, ms_indices)
        output_grad = take_backward_func(ms_x, ms_indices)
    else:
        output = (jit(take_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_indices)
        output_grad = (jit(take_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, ms_indices)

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
def test_take_different_dtypes(mode, dtype):
    """
    Feature: Take test with different data types
    Description: Test mint.take handling of different data types
    Expectation: Expect correct results
    """
    x = generate_random_input((3, 4), dtype)
    indices = generate_random_indices((3, 4), 6, np.int64)

    torch_dtype_map = {
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.bool_: torch.bool,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    torch_indices = torch.tensor(indices, dtype=torch.int64)
    expect = generate_expect_forward_output(torch_x, torch_indices)

    ms_x = ms.Tensor(x)
    ms_indices = ms.Tensor(indices)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = take_forward_func(ms_x, ms_indices)
    else:
        output = (jit(take_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_indices)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for types that support gradient computation
    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, torch_indices, torch.tensor(grad))
        if mode == 'pynative':
            output_grad = take_backward_func(ms_x, ms_indices)
        else:
            output_grad = (jit(take_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x, ms_indices)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_take_bf16(mode):
    """
    Feature: bfloat16 dtype for take.
    Description: mint.take with bf16 input; compare with torch in float32.
    Expectation: forward and backward match torch_cpu after float cast.
    """
    np.random.seed(42)
    x_np = generate_random_input((3, 4), np.float32)
    indices = generate_random_indices((3, 4), 6, np.int64)

    ms_x = ms.Tensor(x_np, dtype=ms.bfloat16)
    ms_indices = ms.Tensor(indices)

    torch_x = torch.tensor(x_np, dtype=torch.bfloat16)
    torch_indices = torch.tensor(indices, dtype=torch.int64)
    expect = generate_expect_forward_output(torch_x, torch_indices)

    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, torch_indices, torch.tensor(grad, dtype=torch.bfloat16))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = take_forward_func(ms_x, ms_indices)
        output_grad = take_backward_func(ms_x, ms_indices)
    else:
        output = (jit(take_forward_func,
                       backend="ms_backend",
                       jit_level="O0"))(ms_x, ms_indices)
        output_grad = (jit(take_backward_func,
                            backend="ms_backend",
                            jit_level="O0"))(ms_x, ms_indices)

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
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_take_complex_dtypes(mode, dtype):
    """
    Feature: Take test with complex data types
    Description: Test mint.take handling of complex data types
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3), dtype)
    indices = generate_random_indices((2, 3), 4, np.int64)

    torch_dtype_map = {
        np.complex64: torch.complex64,
        np.complex128: torch.complex128,
    }
    torch_x = torch.tensor(
        x, dtype=torch_dtype_map.get(
            dtype, torch.complex64))
    torch_indices = torch.tensor(indices, dtype=torch.int64)
    expect = generate_expect_forward_output(torch_x, torch_indices)

    ms_x = ms.Tensor(x)
    ms_indices = ms.Tensor(indices)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = take_forward_func(ms_x, ms_indices)
    else:
        output = (jit(take_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_indices)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for complex types
    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, torch_indices, torch.tensor(grad))
        if mode == 'pynative':
            output_grad = take_backward_func(ms_x, ms_indices)
        else:
            output_grad = (jit(take_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x, ms_indices)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),                      # 0D
    (1,),                    # 1D
    (5,),                    # 1D
    (3, 4),                  # 2D
    (2, 3, 4),               # 3D
    (2, 2, 3, 4),            # 4D
    (2, 2, 2, 3, 4),         # 5D
    (2, 1, 2, 2, 3, 4),      # 6D
    (1, 2, 1, 2, 2, 3, 4),   # 7D
    (2, 1, 2, 1, 2, 2, 3, 4)  # 8D
])
def test_take_dimensions(mode, shape):
    """
    Feature: dimension coverage for take operator.
    Description: test take with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input(shape, np.float32)
    num_elements = max(1, int(np.prod(shape)))
    num_indices = min(num_elements, 10) if num_elements > 0 else 0
    indices = generate_random_indices(
        shape if shape else (
            1,), num_indices, np.int64)

    torch_x = torch.tensor(x)
    torch_indices = torch.tensor(indices)
    expect = generate_expect_forward_output(torch_x, torch_indices)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, torch_indices, torch.tensor(grad))

    ms_x = ms.Tensor(x)
    ms_indices = ms.Tensor(indices)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = take_forward_func(ms_x, ms_indices)
        output_grad = take_backward_func(ms_x, ms_indices)
    else:
        output = (jit(take_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_indices)
        output_grad = (jit(take_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, ms_indices)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_take_empty_tensor(mode):
    """
    Feature: Empty tensor take test
    Description: Test mint.take handling of empty tensors
    Expectation: Expect correct results
    """
    # Empty input tensor
    x = generate_random_input((0,), np.float32)
    indices = np.array([], dtype=np.int64)
    torch_x = torch.tensor(x)
    torch_indices = torch.tensor(indices)
    expect = generate_expect_forward_output(torch_x, torch_indices)

    ms_x = ms.Tensor(x)
    ms_indices = ms.Tensor(indices)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = take_forward_func(ms_x, ms_indices)
    else:
        output = (jit(take_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_indices)

    assert output.shape == expect.shape
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True)

    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, torch_indices, torch.tensor(grad))
    if mode == 'pynative':
        output_grad = take_backward_func(ms_x, ms_indices)
    else:
        output_grad = (jit(take_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, ms_indices)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_take_vmap(mode, batch_size):
    """
    Feature: vmap support for take operator.
    Description: test take with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 3, 4), np.float32)
    # Generate indices for each batch element
    indices = np.array([generate_random_indices((3, 4), 5, np.int64)
                        for _ in range(batch_size)])

    # For PyTorch, compute each batch element separately
    expect_list = []
    for i in range(batch_size):
        torch_x_i = torch.tensor(x[i])
        torch_idx_i = torch.tensor(indices[i])
        expect_list.append(torch.take(torch_x_i, torch_idx_i).numpy())
    expect = np.stack(expect_list)

    def vmap_take(input_x, input_idx):
        return mint.take(input_x, input_idx)

    ms_x = ms.Tensor(x)
    ms_indices = ms.Tensor(indices)
    if mode == 'pynative':
        vmap_func = vmap(vmap_take, in_axes=(0, 0))
    else:
        vmap_func = jit(
            vmap(
                vmap_take,
                in_axes=(
                    0,
                    0)),
            backend="ms_backend",
            jit_level="O0")
    output = vmap_func(ms_x, ms_indices)

    allclose_nparray(expect, output.asnumpy(), equal_nan=True)

    # Test backward for vmap
    # For PyTorch, compute gradient for each batch element separately
    grad = generate_ones_grad((5,), np.float32)
    expect_grad_list = []
    for i in range(batch_size):
        torch_x_i = torch.tensor(x[i], requires_grad=True)
        torch_idx_i = torch.tensor(indices[i])
        out_i = torch.take(torch_x_i, torch_idx_i)
        out_i.backward(torch.tensor(grad))
        expect_grad_list.append(torch_x_i.grad.detach().numpy())
    expect_grad = np.stack(expect_grad_list)

    def forward_fn(x, idx):
        return vmap_func(x, idx).sum()

    def vmap_take_grad(x, idx):
        return ops.grad(forward_fn, (0,))(x, idx)

    if mode == 'KBK':
        output_grad = (jit(vmap_take_grad,
                            backend="ms_backend",
                            jit_level="O0"))(ms_x, ms_indices)
    else:
        output_grad = vmap_take_grad(ms_x, ms_indices)
    allclose_nparray(
        expect_grad,
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_take_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.take functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    indices = generate_random_indices((2, 3), 4, np.int64)

    ms_x = ms.tensor(x)
    ms_indices = ms.tensor(indices)
    pt_x = torch.tensor(x)
    pt_indices = torch.tensor(indices)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        ms_output = mint.take(ms_x, ms_indices)
    else:
        ms_output = (jit(mint.take,
                         backend="ms_backend",
                         jit_level="O0"))(ms_x, ms_indices)
    expect = generate_expect_forward_output(pt_x, pt_indices)
    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True)

    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        pt_x, pt_indices, torch.tensor(grad))
    if mode == 'pynative':
        output_grad = take_backward_func(ms_x, ms_indices)
    else:
        output_grad = (jit(take_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, ms_indices)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_take_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.take and torch_cpu computation results
    Expectation: Expect complete consistency with torch_cpu results
    """
    x = generate_random_input((4, 5), np.float32)
    indices = generate_random_indices((4, 5), 8, np.int64)

    torch_x = torch.tensor(x)
    torch_indices = torch.tensor(indices)
    expect = generate_expect_forward_output(torch_x, torch_indices)

    ms_x = ms.Tensor(x)
    ms_indices = ms.Tensor(indices)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = take_forward_func(ms_x, ms_indices)
    else:
        output = (jit(take_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_indices)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, torch_indices, torch.tensor(grad))
    if mode == 'pynative':
        output_grad = take_backward_func(ms_x, ms_indices)
    else:
        output_grad = (jit(take_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, ms_indices)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_take_large_tensors(mode):
    """
    Feature: Large tensor take test
    Description: Test mint.take handling of large tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((100, 50), dtype)
    indices = generate_random_indices((100, 50), 200, np.int64)

    ms_x = ms.tensor(x)
    ms_indices = ms.tensor(indices)
    pt_x = torch.tensor(x)
    pt_indices = torch.tensor(indices)

    expect = generate_expect_forward_output(pt_x, pt_indices)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = take_forward_func(ms_x, ms_indices)
    else:
        output = (jit(take_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_indices)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True)

    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, dtype)
        expect_grad = generate_expect_backward_output(
            pt_x, pt_indices, torch.tensor(grad))
        if mode == 'pynative':
            output_grad = take_backward_func(ms_x, ms_indices)
        else:
            output_grad = (jit(take_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x, ms_indices)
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
def test_take_special_values(mode, special_type):
    """
    Feature: special value handling for take operator.
    Description: test take with inf, nan, zero, large, small, and negative values.
    Expectation: results match PyTorch implementation.
    """
    x = generate_special_input((3, 4), np.float32, special_type)
    indices = generate_random_indices((3, 4), 6, np.int64)

    torch_x = torch.tensor(x)
    torch_indices = torch.tensor(indices)
    expect = generate_expect_forward_output(torch_x, torch_indices)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, torch_indices, torch.tensor(grad))

    ms_x = ms.Tensor(x)
    ms_indices = ms.Tensor(indices)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = take_forward_func(ms_x, ms_indices)
        output_grad = take_backward_func(ms_x, ms_indices)
    else:
        output = (jit(take_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_indices)
        output_grad = (jit(take_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, ms_indices)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_take_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.take backward propagation is single operator implementation
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3), np.float32)
    indices = generate_random_indices((2, 3), 4, np.int64)

    torch_x = torch.tensor(x)
    torch_indices = torch.tensor(indices)
    expect = generate_expect_forward_output(torch_x, torch_indices)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, torch_indices, torch.tensor(grad))

    ms_x = ms.Tensor(x)
    ms_indices = ms.Tensor(indices)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = take_forward_func(ms_x, ms_indices)
        output_grad = take_backward_func(ms_x, ms_indices)
    else:
        output = (jit(take_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_indices)
        output_grad = (jit(take_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, ms_indices)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_take_boundary_indices(mode):
    """
    Feature: Boundary indices test
    Description: Test mint.take with boundary indices (first and last elements)
    Expectation: Expect correct results
    """
    x = generate_random_input((3, 4), np.float32)
    total_elements = 12
    # Test boundary indices: first element, last element, and some in between
    indices = np.array([0, total_elements - 1, 0, 5,
                       total_elements - 1], dtype=np.int64)

    torch_x = torch.tensor(x)
    torch_indices = torch.tensor(indices)
    expect = generate_expect_forward_output(torch_x, torch_indices)

    ms_x = ms.Tensor(x)
    ms_indices = ms.Tensor(indices)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = take_forward_func(ms_x, ms_indices)
    else:
        output = (jit(take_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_indices)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, torch_indices, torch.tensor(grad))
    if mode == 'pynative':
        output_grad = take_backward_func(ms_x, ms_indices)
    else:
        output_grad = (jit(take_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, ms_indices)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_take_single_element(mode):
    """
    Feature: Single element take test
    Description: Test mint.take with single element input and single index
    Expectation: Expect correct results
    """
    x = np.array([5.0], dtype=np.float32)
    indices = np.array([0], dtype=np.int64)

    torch_x = torch.tensor(x)
    torch_indices = torch.tensor(indices)
    expect = generate_expect_forward_output(torch_x, torch_indices)

    ms_x = ms.Tensor(x)
    ms_indices = ms.Tensor(indices)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = take_forward_func(ms_x, ms_indices)
    else:
        output = (jit(take_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_indices)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, torch_indices, torch.tensor(grad))
    if mode == 'pynative':
        output_grad = take_backward_func(ms_x, ms_indices)
    else:
        output_grad = (jit(take_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, ms_indices)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_take_repeated_indices(mode):
    """
    Feature: Repeated indices test
    Description: Test mint.take with repeated indices
    Expectation: Expect correct results with repeated elements in output
    """
    x = generate_random_input((3, 4), np.float32)
    # Use repeated indices
    indices = np.array([0, 0, 5, 5, 11, 11], dtype=np.int64)

    torch_x = torch.tensor(x)
    torch_indices = torch.tensor(indices)
    expect = generate_expect_forward_output(torch_x, torch_indices)

    ms_x = ms.Tensor(x)
    ms_indices = ms.Tensor(indices)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = take_forward_func(ms_x, ms_indices)
    else:
        output = (jit(take_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_indices)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward with repeated indices
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, torch_indices, torch.tensor(grad))
    if mode == 'pynative':
        output_grad = take_backward_func(ms_x, ms_indices)
    else:
        output_grad = (jit(take_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, ms_indices)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_take_non_contiguous(mode):
    """
    Feature: non-contiguous input support for take operator.
    Description: test take with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    # Generate indices for the transposed shape
    num_indices = 10
    total_elements = int(np.prod(pt_x.shape))
    indices = generate_random_indices(pt_x.shape, num_indices, np.int64)
    pt_indices = torch.tensor(indices)
    ms_indices = ms.Tensor(indices)

    # Forward test
    expect = generate_expect_forward_output(pt_x, pt_indices)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = take_forward_func(ms_x, ms_indices)
    else:
        output = (jit(take_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, ms_indices)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Backward test
    grad = generate_ones_grad(expect.shape, dtype)
    expect_grad = generate_expect_backward_output(
        pt_x, pt_indices, torch.tensor(grad))
    if mode == 'pynative':
        output_grad = take_backward_func(ms_x, ms_indices)
    else:
        output_grad = (jit(take_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, ms_indices)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_take_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for take operator.
    Description: test take with dynamic dimensions and optional dynamic rank inputs.
    Expectation: results match PyTorch implementation and output shape is correct.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Basic dynamic shape combinations
    base_shapes = [
        (None, 3),
        (5, None),
        (None, None),
        (2, None, 4),
        (3, None, 2, None)
    ]

    if has_dynamic_rank:
        base_shapes.extend([
            (None,),
            (3, None, None, 2),
            (None, None, None)
        ])

    for dynamic_shape in base_shapes:
        # Generate concrete shape from dynamic shape template
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(2, 6))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)

        # Generate input data
        x = generate_random_input(concrete_shape, np.float32)
        total_elements = int(np.prod(concrete_shape))
        num_indices = min(total_elements, 8)
        indices = generate_random_indices(
            concrete_shape, num_indices, np.int64)

        # PyTorch reference
        torch_x = torch.tensor(x)
        torch_indices = torch.tensor(indices)
        expect = generate_expect_forward_output(torch_x, torch_indices)

        # MindSpore test
        ms_x = ms.Tensor(x)
        ms_indices = ms.Tensor(indices)

        if mode == 'pynative':
            output = take_forward_func(ms_x, ms_indices)
        else:
            output = (jit(take_forward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms_x, ms_indices)

        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)
        assert output.shape == expect.shape, \
            f"Output shape mismatch: expected {expect.shape}, got {output.shape}"

        # Test backward for dynamic shapes
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, torch_indices, torch.tensor(grad))

        if mode == 'pynative':
            output_grad = take_backward_func(ms_x, ms_indices)
        else:
            output_grad = (jit(take_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x, ms_indices)

        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)
        assert output_grad.shape == concrete_shape, \
            f"Gradient shape mismatch: expected {concrete_shape}, got {output_grad.shape}"
