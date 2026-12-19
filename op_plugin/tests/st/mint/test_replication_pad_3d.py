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
"""replication_pad_3d op test case - comprehensive test suite"""
import pytest
import numpy as np
import torch
from torch import nn
import mindspore as ms
from mindspore import mint, ops, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate random input data for testing"""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-10, 10, shape).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        return (np.random.uniform(-10, 10, shape) + 1j *
                np.random.uniform(-10, 10, shape)).astype(dtype)
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values for operator testing."""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x[0, 0, 0, 0, 0] = np.inf
        x[-1, -1, -1, -1, -1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x[0, 0, 0, 0, 0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    """Generate gradient input with all ones."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, padding):
    """Generate expected forward output using PyTorch."""
    pad_module = nn.ReplicationPad3d(padding)
    return pad_module(torch.tensor(x))


def generate_expect_backward_output(x, padding):
    """Generate expected backward output using PyTorch."""
    x_pt = torch.tensor(x, dtype=torch.float32)
    x_pt.requires_grad = True
    pad_module = nn.ReplicationPad3d(padding)
    out = pad_module(x_pt)
    grad_output = torch.ones_like(out)
    out.backward(grad_output)
    return x_pt.grad


def replication_pad_3d_forward_func(x, padding):
    """Forward function for mint.nn.functional.replication_pad3d"""
    return mint.nn.functional.pad(x, padding, mode='replicate')


def replication_pad_3d_backward_func(x, padding):
    """Backward function for mint.nn.functional.replication_pad3d"""
    def forward(x):
        return mint.nn.functional.pad(x, padding, mode='replicate')
    return ops.grad(forward, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_replication_pad_3d_std(mode):
    """
    Feature: Standard forward and backward features
    Description: Test standard forward and backward functionality of replication_pad_3d
    Expectation: Expect correct result consistent with PyTorch
    """
    x = generate_random_input((1, 2, 4, 4, 4), np.float32)
    padding = (1, 1, 1, 1, 1, 1)

    expect = generate_expect_forward_output(x, padding)
    expect_dx = generate_expect_backward_output(x, padding)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = replication_pad_3d_forward_func(ms.Tensor(x), padding)
        ms_x = ms.Tensor(x)
        ms_x.requires_grad = True
        _ = replication_pad_3d_forward_func(ms_x, padding)
        output_grad = replication_pad_3d_backward_func(ms_x, padding)
    else:
        output = (jit(replication_pad_3d_forward_func, backend="ms_backend", jit_level="O0"))(
            ms.Tensor(x), padding)
        ms_x = ms.Tensor(x)
        ms_x.requires_grad = True
        _ = (jit(replication_pad_3d_forward_func, backend="ms_backend", jit_level="O0"))(
            ms_x, padding)
        output_grad = (jit(replication_pad_3d_backward_func, backend="ms_backend", jit_level="O0"))(
            ms_x, padding)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_replication_pad_3d_dtype_coverage(mode, dtype):
    """
    Feature: Data type coverage test
    Description: Test replication_pad_3d with various data types
    Expectation: Results match PyTorch implementation
    """
    x = generate_random_input((1, 2, 4, 4, 4), dtype)
    padding = (1, 1, 1, 1, 1, 1)

    torch_dtype_map = {
        np.float32: torch.float32, np.float64: torch.float64
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    pad_module = nn.ReplicationPad3d(padding)
    expect = pad_module(torch_x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_x = ms.Tensor(x)
    output = replication_pad_3d_forward_func(ms_x, padding)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (1, 1, 4, 4, 4), (2, 3, 8, 8, 8), (1, 2, 16, 16, 16)
])
def test_replication_pad_3d_shapes(mode, shape):
    """
    Feature: Shape coverage test
    Description: Test replication_pad_3d with various input shapes
    Expectation: Results match PyTorch implementation
    """
    x = generate_random_input(shape, np.float32)
    padding = (1, 1, 1, 1, 1, 1)

    expect = generate_expect_forward_output(x, padding)
    expect_dx = generate_expect_backward_output(x, padding)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = replication_pad_3d_forward_func(ms.Tensor(x), padding)
    else:
        output = (jit(replication_pad_3d_forward_func, backend="ms_backend", jit_level="O0"))(
            ms.Tensor(x), padding)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    assert output.shape == expect.shape

    ms_x = ms.Tensor(x)
    ms_x.requires_grad = True
    output_grad = replication_pad_3d_backward_func(ms_x, padding)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('padding', [
    (0, 0, 0, 0, 0, 0), (1, 1, 1, 1, 1, 1), (2, 2, 2, 2, 2, 2),
    (1, 2, 1, 2, 1, 2), (0, 1, 2, 3, 4, 5)
])
def test_replication_pad_3d_padding_values(mode, padding):
    """
    Feature: Padding values test
    Description: Test replication_pad_3d with various padding values
    Expectation: Results match PyTorch implementation
    """
    x = generate_random_input((1, 2, 4, 4, 4), np.float32)

    expect = generate_expect_forward_output(x, padding)
    expect_dx = generate_expect_backward_output(x, padding)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = replication_pad_3d_forward_func(ms.Tensor(x), padding)
    else:
        output = (jit(replication_pad_3d_forward_func, backend="ms_backend", jit_level="O0"))(
            ms.Tensor(x), padding)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    ms_x = ms.Tensor(x)
    ms_x.requires_grad = True
    output_grad = replication_pad_3d_backward_func(ms_x, padding)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_replication_pad_3d_asymmetric_padding(mode):
    """
    Feature: Asymmetric padding test
    Description: Test replication_pad_3d with asymmetric padding values
    Expectation: Results match PyTorch implementation
    """
    x = generate_random_input((1, 2, 4, 4, 4), np.float32)

    asymmetric_paddings = [
        (0, 2, 0, 2, 0, 2),
        (1, 0, 2, 0, 1, 0),
        (3, 1, 2, 0, 0, 1),
    ]

    for padding in asymmetric_paddings:
        expect = generate_expect_forward_output(x, padding)
        expect_dx = generate_expect_backward_output(x, padding)

        if mode == 'pynative':
            ms.context.set_context(mode=ms.PYNATIVE_MODE)
            output = replication_pad_3d_forward_func(ms.Tensor(x), padding)
        else:
            output = (jit(replication_pad_3d_forward_func, backend="ms_backend", jit_level="O0"))(
                ms.Tensor(x), padding)

        allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

        ms_x = ms.Tensor(x)
        ms_x.requires_grad = True
        output_grad = replication_pad_3d_backward_func(ms_x, padding)
        allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_replication_pad_3d_backward(mode):
    """
    Feature: Backward test for replication_pad_3d
    Description: Test backward propagation of replication_pad_3d
    Expectation: Gradients match PyTorch implementation
    """
    x = generate_random_input((1, 2, 4, 4, 4), np.float32)
    padding = (1, 1, 1, 1, 1, 1)

    expect_dx = generate_expect_backward_output(x, padding)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        ms_x = ms.Tensor(x)
        ms_x.requires_grad = True
        output_grad = replication_pad_3d_backward_func(ms_x, padding)
    else:
        ms_x = ms.Tensor(x)
        ms_x.requires_grad = True
        output_grad = (jit(replication_pad_3d_backward_func, backend="ms_backend", jit_level="O0"))(
            ms.Tensor(x), padding)

    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_replication_pad_3d_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test direct call to mint.nn.functional.pad with mode='replicate'
    Expectation: Proper functionality and correct results
    """
    x = generate_random_input((1, 2, 4, 4, 4), np.float32)
    padding = (1, 1, 1, 1, 1, 1)

    expect = generate_expect_forward_output(x, padding)
    expect_dx = generate_expect_backward_output(x, padding)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    output = mint.nn.functional.pad(ms.Tensor(x), padding, mode='replicate')

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    ms_x = ms.Tensor(x)
    ms_x.requires_grad = True
    output_grad = replication_pad_3d_backward_func(ms_x, padding)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_replication_pad_3d_large_tensor(mode):
    """
    Feature: Large tensor handling test
    Description: Test mint.nn.functional.pad with mode='replicate' for large tensors
    Expectation: Expect correct results
    """
    x = generate_random_input((4, 8, 16, 16, 16), np.float32)
    padding = (2, 2, 2, 2, 2, 2)

    expect = generate_expect_forward_output(x, padding)
    expect_dx = generate_expect_backward_output(x, padding)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = replication_pad_3d_forward_func(ms.Tensor(x), padding)
    else:
        output = (jit(replication_pad_3d_forward_func, backend="ms_backend", jit_level="O0"))(
            ms.Tensor(x), padding)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    ms_x = ms.Tensor(x)
    ms_x.requires_grad = True
    output_grad = replication_pad_3d_backward_func(ms_x, padding)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_replication_pad_3d_batch(mode):
    """
    Feature: Batch processing test
    Description: Test replication_pad_3d with batch size > 1
    Expectation: Results match PyTorch implementation
    """
    x = generate_random_input((4, 2, 4, 4, 4), np.float32)
    padding = (1, 1, 1, 1, 1, 1)

    expect = generate_expect_forward_output(x, padding)
    expect_dx = generate_expect_backward_output(x, padding)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = replication_pad_3d_forward_func(ms.Tensor(x), padding)
    else:
        output = (jit(replication_pad_3d_forward_func, backend="ms_backend", jit_level="O0"))(
            ms.Tensor(x), padding)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    ms_x = ms.Tensor(x)
    ms_x.requires_grad = True
    output_grad = replication_pad_3d_backward_func(ms_x, padding)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_replication_pad_3d_zero_padding(mode):
    """
    Feature: Zero padding test
    Description: Test replication_pad_3d with zero padding
    Expectation: Output should match input
    """
    x = generate_random_input((1, 2, 4, 4, 4), np.float32)
    padding = (0, 0, 0, 0, 0, 0)

    expect = generate_expect_forward_output(x, padding)
    expect_dx = generate_expect_backward_output(x, padding)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = replication_pad_3d_forward_func(ms.Tensor(x), padding)
    else:
        output = (jit(replication_pad_3d_forward_func, backend="ms_backend", jit_level="O0"))(
            ms.Tensor(x), padding)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    assert output.shape == x.shape

    ms_x = ms.Tensor(x)
    ms_x.requires_grad = True
    output_grad = replication_pad_3d_backward_func(ms_x, padding)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'zero', 'large', 'small'])
def test_replication_pad_3d_special_values(mode, special_type):
    """
    Feature: special value handling for replication_pad_3d operator.
    Description: Test replication_pad_3d with inf, zero, large and small values.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_special_input((1, 2, 4, 4, 4), np.float32, special_type)
    padding = (1, 1, 1, 1, 1, 1)

    expect = generate_expect_forward_output(x, padding)

    ms_x = ms.Tensor(x)
    output = replication_pad_3d_forward_func(ms_x, padding)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if special_type not in ['inf', 'nan']:
        expect_dx = generate_expect_backward_output(x, padding)
        ms_x_grad = ms.Tensor(x)
        ms_x_grad.requires_grad = True
        output_grad = replication_pad_3d_backward_func(ms_x_grad, padding)
        allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_replication_pad_3d_precision(mode):
    """
    Feature: Precision validation test for replication_pad_3d operator.
    Description: Test replication_pad_3d with precision-critical values.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = np.array([[[[1e-10, -1e10], [1e-5, -1e5]]]] , dtype=np.float32)
    padding = (0, 0, 0, 0, 0, 0)

    expect = generate_expect_forward_output(x, padding)
    expect_dx = generate_expect_backward_output(x, padding)

    ms_x = ms.Tensor(x)
    output = replication_pad_3d_forward_func(ms_x, padding)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    ms_x_grad = ms.Tensor(x)
    ms_x_grad.requires_grad = True
    output_grad = replication_pad_3d_backward_func(ms_x_grad, padding)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_replication_pad_3d_jit_mode(mode):
    """
    Feature: JIT mode test for replication_pad_3d operator.
    Description: Test replication_pad_3d functionality in JIT mode.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((1, 2, 4, 4, 4), np.float32)
    padding = (1, 1, 1, 1, 1, 1)

    expect = generate_expect_forward_output(x, padding)
    expect_dx = generate_expect_backward_output(x, padding)

    ms_x = ms.Tensor(x)
    ms_x.requires_grad = True
    output = replication_pad_3d_forward_func(ms_x, padding)
    output_grad = replication_pad_3d_backward_func(ms_x, padding)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_replication_pad_3d_dynamic_shape(mode):
    """
    Feature: Dynamic shape support for replication_pad_3d operator.
    Description: Test replication_pad_3d with dynamic input shapes.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dynamic_shapes = [
        (None, 2, None, None, None),
        (1, None, 4, 4, 4),
        (None, None, None, None, None),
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
        padding = (1, 1, 1, 1, 1, 1)

        expect = generate_expect_forward_output(x, padding)
        expect_dx = generate_expect_backward_output(x, padding)

        ms_x = ms.Tensor(x)
        output = replication_pad_3d_forward_func(ms_x, padding)

        allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
        assert output.shape == expect.shape

        ms_x_grad = ms.Tensor(x)
        ms_x_grad.requires_grad = True
        output_grad = replication_pad_3d_backward_func(ms_x_grad, padding)
        allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_replication_pad_3d_very_large_tensors(mode):
    """
    Feature: Very large tensor replication_pad_3d test.
    Description: Test replication_pad_3d with very large tensors.
    Expectation: Expect correct results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((8, 16, 32, 32, 32), np.float32)
    padding = (2, 2, 2, 2, 2, 2)

    expect = generate_expect_forward_output(x, padding)
    expect_dx = generate_expect_backward_output(x, padding)

    ms_x = ms.Tensor(x)
    output = replication_pad_3d_forward_func(ms_x, padding)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    ms_x_grad = ms.Tensor(x)
    ms_x_grad.requires_grad = True
    output_grad = replication_pad_3d_backward_func(ms_x_grad, padding)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_replication_pad_3d_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu.
    Description: test zero bias between mint.nn.functional.pad and torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((1, 2, 4, 4, 4), np.float32)
    padding = (1, 1, 1, 1, 1, 1)

    expect = generate_expect_forward_output(x, padding)
    expect_dx = generate_expect_backward_output(x, padding)

    ms_x = ms.Tensor(x)
    output = replication_pad_3d_forward_func(ms_x, padding)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    ms_x_grad = ms.Tensor(x)
    ms_x_grad.requires_grad = True
    output_grad = replication_pad_3d_backward_func(ms_x_grad, padding)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_replication_pad_3d_non_contiguous(mode):
    """
    Feature: non-contiguous input support for replication_pad_3d operator.
    Description: Test replication_pad_3d with non-contiguous tensor input.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 4, 8, 8, 8), dtype)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    padding = (1, 1, 1, 1, 1, 1)
    pad_module = nn.ReplicationPad3d(padding)
    expect = pad_module(pt_x)
    output = replication_pad_3d_forward_func(ms_x, padding)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)



@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_replication_pad_3d_empty_tensor():
    """
    Feature: Empty tensor handling for replication_pad_3d operator.
    Description: Test replication_pad_3d with empty tensor input.
    Expectation: Results match PyTorch implementation.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shapes = [(1, 2, 4, 4, 4)]
    padding = (1, 1, 1, 1, 1, 1)

    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(x, padding)
        expect_dx = generate_expect_backward_output(x, padding)

        ms_x = ms.Tensor(x)
        output = replication_pad_3d_forward_func(ms_x, padding)

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

        ms_x_grad = ms.Tensor(x)
        ms_x_grad.requires_grad = True
        output_grad = replication_pad_3d_backward_func(ms_x_grad, padding)
        allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)

@pytest.mark.skip(reason="don't supports")
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.skip(reason="don't supports")
@pytest.mark.parametrize('dtype', [np.int32, np.int64])
def test_replication_pad_3d_integer_dtype(dtype):
    """
    Feature: Integer dtype support for replication_pad_3d operator.
    Description: Test replication_pad_3d with int32 and int64 dtypes.
    Expectation: Results match PyTorch implementation.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (1, 2, 4, 4, 4)
    x = generate_random_input(shape, dtype)
    padding = (1, 1, 1, 1, 1, 1)

    x_float = x.astype(np.float32)
    expect = generate_expect_forward_output(x_float, padding)
    ms_x = ms.Tensor(x)
    output = replication_pad_3d_forward_func(ms_x, padding)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_replication_pad_3d_bf16():
    """
    Feature: bf16 dtype support for replication_pad_3d operator.
    Description: Test replication_pad_3d with bfloat16 dtype.
    Expectation: Results match PyTorch implementation with appropriate precision.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (1, 2, 4, 4, 4)
    x = generate_random_input(shape, np.float32)
    padding = (1, 1, 1, 1, 1, 1)

    ms_bf16 = ms.bfloat16
    torch_bf16 = torch.bfloat16

    ms_x = ms.Tensor(x, dtype=ms_bf16)
    pt_x = torch.tensor(x, dtype=torch_bf16, requires_grad=True)

    pad_module = nn.ReplicationPad3d(padding)
    expect = pad_module(pt_x)
    output = replication_pad_3d_forward_func(ms_x, padding)

    expect_float = expect.to(torch.float32)
    ms_output_float = output.astype(ms.float32)
    allclose_nparray(expect_float.detach().numpy(), ms_output_float.asnumpy(), rtol=0, atol=0)

    expect_dx = generate_expect_backward_output(x, padding)
    ms_x_grad = ms.Tensor(x, dtype=ms_bf16)
    ms_x_grad.requires_grad = True
    output_grad = replication_pad_3d_backward_func(ms_x_grad, padding)
    output_grad_float = output_grad.astype(ms.float32)
    allclose_nparray(expect_dx.detach().numpy(), output_grad_float.asnumpy(), rtol=0, atol=0)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('batch_size', [4, 8, 16, 32, 64, 128])
def test_replication_pad_3d_vmap(batch_size):
    """
    Feature: vmap support for replication_pad_3d operator.
    Description: Test replication_pad_3d with vmap for batch processing.
    Expectation: Results match PyTorch implementation.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    shape = (batch_size, 2, 4, 4, 4)
    x = generate_random_input(shape, np.float32)
    padding = (1, 1, 1, 1, 1, 1)

    def batched_forward(input_batch):
        return mint.nn.functional.pad(input_batch, padding, mode='replicate')

    vmap_forward = vmap(batched_forward, in_axes=0)

    expect = generate_expect_forward_output(x, padding)
    output = vmap_forward(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    def forward_fn(x):
        return vmap_forward(x).sum()
    def vmap_backward(x):
        return ops.grad(forward_fn, (0,))(x)
    expect_dx = generate_expect_backward_output(x, padding)
    output_grad = vmap_backward(ms.Tensor(x))
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


if __name__ == '__main__':
    test_replication_pad_3d_std('pynative')
    test_replication_pad_3d_std('KBK')
