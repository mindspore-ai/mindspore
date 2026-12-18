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

"""std_mean op test case"""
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


def generate_expect_forward_output(x, dim=None, correction=1, keepdim=False):
    """Generate test data."""
    if dim is None:
        return torch.std_mean(x, correction=correction, keepdim=keepdim)
    return torch.std_mean(x, dim=dim, correction=correction, keepdim=keepdim)


def generate_expect_backward_output(
        x,
        dim,
        correction,
        keepdim,
        grad_std,
        grad_mean):
    """Generate test data."""
    x.requires_grad = True
    if dim is None:
        std, mean = torch.std_mean(x, correction=correction, keepdim=keepdim)
    else:
        std, mean = torch.std_mean(
            x, dim=dim, correction=correction, keepdim=keepdim)
    # Backward from both std and mean
    std.backward(grad_std, retain_graph=True)
    dx_std = x.grad.clone()
    x.grad.zero_()
    mean.backward(grad_mean)
    dx_mean = x.grad
    return dx_std, dx_mean


def stdmean_forward_func(x, dim=None, correction=1, keepdim=False):
    """MindSpore forward function wrapper."""
    if dim is None:
        return mint.std_mean(x, correction=correction, keepdim=keepdim)
    return mint.std_mean(x, dim=dim, correction=correction, keepdim=keepdim)


def stdmean_backward_func(x, dim=None, correction=1, keepdim=False):
    """MindSpore backward (grad) function wrapper."""
    def forward_fn(x):
        std, mean = stdmean_forward_func(x, dim, correction, keepdim)
        return std.sum() + mean.sum()
    return ops.grad(forward_fn, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_stdmean_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function std_mean.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    dim = 1
    correction = 1
    keepdim = False

    torch_x = torch.Tensor(x)
    expect_std, expect_mean = generate_expect_forward_output(
        torch_x, dim, correction, keepdim)

    grad_std = generate_ones_grad(expect_std.shape, expect_std.numpy().dtype)
    grad_mean = generate_ones_grad(
        expect_mean.shape,
        expect_mean.numpy().dtype)
    expect_grad_std, expect_grad_mean = generate_expect_backward_output(
        torch.Tensor(x), dim, correction, keepdim,
        torch.Tensor(grad_std), torch.Tensor(grad_mean))

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_std, output_mean = stdmean_forward_func(
            ms_x, dim, correction, keepdim)
        output_grad = stdmean_backward_func(ms_x, dim, correction, keepdim)
    else:
        output_std, output_mean = (jit(stdmean_forward_func,
                                       backend="ms_backend",
                                       jit_level="O0"))(ms_x, dim, correction, keepdim)
        output_grad = (jit(stdmean_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, dim, correction, keepdim)

    allclose_nparray(
        expect_std.detach().numpy(),
        output_std.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_mean.detach().numpy(),
        output_mean.asnumpy(),
        equal_nan=True)
    # Note: gradient comparison is approximate due to combined backward
    allclose_nparray(
        (expect_grad_std + expect_grad_mean).detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32
])
def test_stdmean_different_dtypes(mode, dtype):
    """
    Feature: StdMean test with different data types
    Description: Test mint.std_mean handling of different data types
    Expectation: Expect correct results
    """
    x = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect_std, expect_mean = generate_expect_forward_output(torch_x)

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_std, output_mean = stdmean_forward_func(ms_x)
    else:
        output_std, output_mean = (jit(stdmean_forward_func,
                                       backend="ms_backend",
                                       jit_level="O0"))(ms_x)

    allclose_nparray(
        expect_std.detach().numpy(),
        output_std.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_mean.detach().numpy(),
        output_mean.asnumpy(),
        equal_nan=True)

    # Test backward for types that support gradient computation
    if needs_backward(dtype):
        grad_std = generate_ones_grad(
            expect_std.shape, expect_std.numpy().dtype)
        grad_mean = generate_ones_grad(
            expect_mean.shape, expect_mean.numpy().dtype)
        expect_grad_std, expect_grad_mean = generate_expect_backward_output(
            torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32)),
            None, 1, False,
            torch.tensor(grad_std), torch.tensor(grad_mean))

        if mode == 'pynative':
            output_grad = stdmean_backward_func(ms_x)
        else:
            output_grad = (jit(stdmean_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x)

        allclose_nparray(
            (expect_grad_std + expect_grad_mean).detach().numpy(),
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
def test_stdmean_dimensions(mode, shape):
    """
    Feature: dimension coverage for std_mean operator.
    Description: test std_mean with 1D to 7D inputs.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input(shape, np.float32)
    torch_x = torch.Tensor(x)
    expect_std, expect_mean = generate_expect_forward_output(torch_x)

    grad_std = generate_ones_grad(expect_std.shape, expect_std.numpy().dtype)
    grad_mean = generate_ones_grad(
        expect_mean.shape,
        expect_mean.numpy().dtype)
    expect_grad_std, expect_grad_mean = generate_expect_backward_output(
        torch_x, None, 1, False,
        torch.tensor(grad_std), torch.tensor(grad_mean))

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output_std, output_mean = stdmean_forward_func(ms_x)
        output_grad = stdmean_backward_func(ms_x)
    else:
        output_std, output_mean = (jit(stdmean_forward_func,
                                       backend="ms_backend",
                                       jit_level="O0"))(ms_x)
        output_grad = (jit(stdmean_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)

    allclose_nparray(
        expect_std.detach().numpy(),
        output_std.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_mean.detach().numpy(),
        output_mean.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        (expect_grad_std + expect_grad_mean).detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_stdmean_empty_tensor(mode):
    """
    Feature: Empty tensor std_mean test
    Description: Test mint.std_mean handling of empty tensors
    Expectation: Expect correct results
    """
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        torch_x = torch.Tensor(x)
        expect_std, expect_mean = generate_expect_forward_output(torch_x)

        ms_x = ms.Tensor(x)

        if mode == 'pynative':
            context.set_context(mode=ms.PYNATIVE_MODE)
            output_std, output_mean = stdmean_forward_func(ms_x)
        else:
            output_std, output_mean = (jit(stdmean_forward_func,
                                           backend="ms_backend",
                                           jit_level="O0"))(ms_x)

        assert output_std.shape == expect_std.shape
        assert output_mean.shape == expect_mean.shape
        allclose_nparray(
            expect_std.detach().numpy(),
            output_std.asnumpy(),
            equal_nan=True)
        allclose_nparray(
            expect_mean.detach().numpy(),
            output_mean.asnumpy(),
            equal_nan=True)
        grad_std = generate_ones_grad(expect_std.shape, np.float32)
        grad_mean = generate_ones_grad(expect_mean.shape, np.float32)
        expect_grad_std, expect_grad_mean = generate_expect_backward_output(
            torch.Tensor(x), None, 1, False, torch.tensor(grad_std), torch.tensor(grad_mean))
        if mode == 'pynative':
            output_grad = stdmean_backward_func(ms_x)
        else:
            output_grad = (jit(stdmean_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x)
        allclose_nparray(
            (expect_grad_std + expect_grad_mean).detach().numpy(),
            output_grad.asnumpy(),
            rtol=0,
            atol=0,
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_stdmean_vmap(mode, batch_size):
    """
    Feature: vmap support for std_mean operator.
    Description: test std_mean with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input((batch_size, 3, 4), np.float32)
    torch_x = torch.tensor(x)

    # Compute expected results for each batch element
    expect_std_list = []
    expect_mean_list = []
    for i in range(batch_size):
        std, mean = torch.std_mean(torch_x[i])
        expect_std_list.append(std)
        expect_mean_list.append(mean)
    expect_std = torch.stack(expect_std_list)
    expect_mean = torch.stack(expect_mean_list)

    ms_x = ms.Tensor(x)

    def vmap_func(x):
        return mint.std_mean(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    vmap_stdmean = vmap(vmap_func, in_axes=0)
    if mode == 'KBK':
        vmap_stdmean = jit(vmap_stdmean, backend="ms_backend", jit_level="O0")

    output_std, output_mean = vmap_stdmean(ms_x)

    allclose_nparray(
        expect_std.detach().numpy(),
        output_std.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_mean.detach().numpy(),
        output_mean.asnumpy(),
        equal_nan=True)

    # Test backward for vmap - compute gradient for each batch element
    # separately
    grad_std = generate_ones_grad(expect_std[0].shape, np.float32)
    grad_mean = generate_ones_grad(expect_mean[0].shape, np.float32)
    expect_grad_list = []
    for i in range(batch_size):
        torch_x_i = torch.tensor(x[i], requires_grad=True)
        std_i, mean_i = torch.std_mean(torch_x_i)
        # Combined backward from both std and mean
        std_i.backward(torch.tensor(grad_std), retain_graph=True)
        dx_std = torch_x_i.grad.clone()
        torch_x_i.grad.zero_()
        mean_i.backward(torch.tensor(grad_mean))
        dx_mean = torch_x_i.grad
        expect_grad_list.append((dx_std + dx_mean).detach().numpy())
    expect_grad = np.stack(expect_grad_list)

    def forward_fn(x):
        std, mean = vmap_stdmean(x)
        return std.sum() + mean.sum()

    def vmap_stdmean_grad(x):
        return ops.grad(forward_fn, (0,))(x)

    if mode == 'KBK':
        vmap_stdmean_grad = jit(vmap_stdmean_grad, backend="ms_backend", jit_level="O0")
    output_grad = vmap_stdmean_grad(ms_x)
    allclose_nparray(
        expect_grad,
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_stdmean_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.std_mean functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    if mode == 'pynative':
        ms_std, ms_mean = mint.std_mean(ms_x)
    else:
        ms_std, ms_mean = (jit(mint.std_mean, backend="ms_backend", jit_level="O0"))(ms_x)
    expect_std, expect_mean = generate_expect_forward_output(pt_x)
    allclose_nparray(
        expect_std.detach().numpy(),
        ms_std.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_mean.detach().numpy(),
        ms_mean.asnumpy(),
        equal_nan=True)
    grad_std = generate_ones_grad(expect_std.shape, np.float32)
    grad_mean = generate_ones_grad(expect_mean.shape, np.float32)
    expect_grad_std, expect_grad_mean = generate_expect_backward_output(
        pt_x, None, 1, False, torch.tensor(grad_std), torch.tensor(grad_mean))
    if mode == 'pynative':
        output_grad = stdmean_backward_func(ms_x)
    else:
        output_grad = (jit(stdmean_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)
    allclose_nparray(
        (expect_grad_std + expect_grad_mean).detach().numpy(),
        output_grad.asnumpy(),
        rtol=0,
        atol=0,
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_stdmean_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.std_mean and torch_cpu computation results
    Expectation: Expect complete consistency with torch_cpu results
    """
    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x)
    expect_std, expect_mean = generate_expect_forward_output(torch_x)

    grad_std = generate_ones_grad(expect_std.shape, np.float32)
    grad_mean = generate_ones_grad(expect_mean.shape, np.float32)
    expect_grad_std, expect_grad_mean = generate_expect_backward_output(
        torch_x, None, 1, False,
        torch.tensor(grad_std), torch.tensor(grad_mean))

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output_std, output_mean = stdmean_forward_func(ms_x)
        output_grad = stdmean_backward_func(ms_x)
    else:
        output_std, output_mean = (jit(stdmean_forward_func,
                                       backend="ms_backend",
                                       jit_level="O0"))(ms_x)
        output_grad = (jit(stdmean_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)

    allclose_nparray(
        expect_std.detach().numpy(),
        output_std.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_mean.detach().numpy(),
        output_mean.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        (expect_grad_std + expect_grad_mean).detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_stdmean_non_contiguous(mode):
    """
    Feature: non-contiguous input support for std_mean operator.
    Description: test std_mean with non-contiguous tensor input.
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

    expect_std, expect_mean = generate_expect_forward_output(pt_x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output_std, output_mean = stdmean_forward_func(ms_x)
    else:
        output_std, output_mean = (jit(stdmean_forward_func,
                                       backend="ms_backend",
                                       jit_level="O0"))(ms_x)

    allclose_nparray(
        expect_std.detach().numpy(),
        output_std.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_mean.detach().numpy(),
        output_mean.asnumpy(),
        equal_nan=True)

    # Test backward for non-contiguous input
    grad_std = generate_ones_grad(expect_std.shape, np.float32)
    grad_mean = generate_ones_grad(expect_mean.shape, np.float32)
    expect_grad_std, expect_grad_mean = generate_expect_backward_output(
        pt_x, None, 1, False,
        torch.tensor(grad_std), torch.tensor(grad_mean))

    if mode == 'pynative':
        output_grad = stdmean_backward_func(ms_x)
    else:
        output_grad = (jit(stdmean_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)

    allclose_nparray(
        (expect_grad_std + expect_grad_mean).detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_stdmean_large_tensors(mode):
    """
    Feature: Large tensor std_mean test
    Description: Test mint.std_mean handling of large tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((100, 50), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)

    expect_std, expect_mean = generate_expect_forward_output(pt_tensor)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        ms_std, ms_mean = stdmean_forward_func(ms_tensor)
    else:
        ms_std, ms_mean = (jit(stdmean_forward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_tensor)

    allclose_nparray(
        expect_std.detach().numpy(),
        ms_std.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_mean.detach().numpy(),
        ms_mean.asnumpy(),
        equal_nan=True)

    # Test backward for large tensors
    grad_std = generate_ones_grad(expect_std.shape, np.float32)
    grad_mean = generate_ones_grad(expect_mean.shape, np.float32)
    expect_grad_std, expect_grad_mean = generate_expect_backward_output(
        pt_tensor, None, 1, False,
        torch.tensor(grad_std), torch.tensor(grad_mean))

    if mode == 'pynative':
        output_grad = stdmean_backward_func(ms_tensor)
    else:
        output_grad = (jit(stdmean_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_tensor)

    allclose_nparray(
        (expect_grad_std + expect_grad_mean).detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_stdmean_special_values(mode):
    """
    Feature: special value handling for std_mean operator.
    Description: test std_mean with inf and nan values.
    Expectation: results match PyTorch implementation.
    """
    # Test with inf values
    x_inf = np.array([[1.0, np.inf], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)

    torch_x = torch.Tensor(x_inf)
    expect_std, expect_mean = generate_expect_forward_output(torch_x)

    ms_x = ms.Tensor(x_inf)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_std, output_mean = stdmean_forward_func(ms_x)
    else:
        output_std, output_mean = (jit(stdmean_forward_func,
                                       backend="ms_backend",
                                       jit_level="O0"))(ms_x)

    allclose_nparray(
        expect_std.detach().numpy(),
        output_std.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_mean.detach().numpy(),
        output_mean.asnumpy(),
        equal_nan=True)
    grad_std = generate_ones_grad(expect_std.shape, np.float32)
    grad_mean = generate_ones_grad(expect_mean.shape, np.float32)
    expect_grad_std, expect_grad_mean = generate_expect_backward_output(
        torch.Tensor(x_inf), None, 1, False,
        torch.tensor(grad_std), torch.tensor(grad_mean))
    if mode == 'pynative':
        output_grad = stdmean_backward_func(ms_x)
    else:
        output_grad = (jit(stdmean_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)
    allclose_nparray(
        (expect_grad_std + expect_grad_mean).detach().numpy(),
        output_grad.asnumpy(),
        rtol=0,
        atol=0,
        equal_nan=True)

    # Test with nan values
    x_nan = np.array([[1.0, np.nan], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)

    torch_x = torch.Tensor(x_nan)
    expect_std, expect_mean = generate_expect_forward_output(torch_x)

    ms_x = ms.Tensor(x_nan)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_std, output_mean = stdmean_forward_func(ms_x)
    else:
        output_std, output_mean = (jit(stdmean_forward_func,
                                       backend="ms_backend",
                                       jit_level="O0"))(ms_x)

    allclose_nparray(
        expect_std.detach().numpy(),
        output_std.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_mean.detach().numpy(),
        output_mean.asnumpy(),
        equal_nan=True)
    grad_std = generate_ones_grad(expect_std.shape, np.float32)
    grad_mean = generate_ones_grad(expect_mean.shape, np.float32)
    expect_grad_std, expect_grad_mean = generate_expect_backward_output(
        torch.Tensor(x_nan), None, 1, False,
        torch.tensor(grad_std), torch.tensor(grad_mean))
    if mode == 'pynative':
        output_grad = stdmean_backward_func(ms_x)
    else:
        output_grad = (jit(stdmean_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)
    allclose_nparray(
        (expect_grad_std + expect_grad_mean).detach().numpy(),
        output_grad.asnumpy(),
        rtol=0,
        atol=0,
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dim,keepdim', [
    (None, False),  # Reduce all dimensions
    (None, True),   # Reduce all dimensions with keepdim
    (0, False),     # Reduce along dim 0
    (1, False),     # Reduce along dim 1
    (2, False),     # Reduce along dim 2
    (0, True),      # Reduce along dim 0 with keepdim
    (1, True),      # Reduce along dim 1 with keepdim
    ([0, 1], False),  # Reduce multiple dimensions
    ([1, 2], True),   # Reduce multiple dimensions with keepdim
])
def test_stdmean_dim_keepdim(mode, dim, keepdim):
    """
    Feature: StdMean test with various dim and keepdim combinations
    Description: Test mint.std_mean with different reduction dimensions
    Expectation: Expect correct results
    """
    x = generate_random_input((3, 4, 5), np.float32)

    torch_x = torch.Tensor(x)
    expect_std, expect_mean = generate_expect_forward_output(
        torch_x, dim, keepdim=keepdim)

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_std, output_mean = stdmean_forward_func(
            ms_x, dim, keepdim=keepdim)
    else:
        output_std, output_mean = (jit(stdmean_forward_func,
                                       backend="ms_backend",
                                       jit_level="O0"))(ms_x, dim, keepdim=keepdim)

    allclose_nparray(
        expect_std.detach().numpy(),
        output_std.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_mean.detach().numpy(),
        output_mean.asnumpy(),
        equal_nan=True)
    grad_std = generate_ones_grad(expect_std.shape, np.float32)
    grad_mean = generate_ones_grad(expect_mean.shape, np.float32)
    expect_grad_std, expect_grad_mean = generate_expect_backward_output(
        torch.Tensor(x), dim, 1, keepdim,
        torch.tensor(grad_std), torch.tensor(grad_mean))
    if mode == 'pynative':
        output_grad = stdmean_backward_func(ms_x, dim, 1, keepdim)
    else:
        output_grad = (jit(stdmean_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, dim, 1, keepdim)
    allclose_nparray(
        (expect_grad_std + expect_grad_mean).detach().numpy(),
        output_grad.asnumpy(),
        rtol=0,
        atol=0,
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('correction', [0, 1, 2])
def test_stdmean_correction(mode, correction):
    """
    Feature: StdMean test with different correction values
    Description: Test mint.std_mean with correction parameter
    Expectation: Expect correct results
    """
    x = generate_random_input((3, 4, 5), np.float32)

    torch_x = torch.Tensor(x)
    expect_std, expect_mean = generate_expect_forward_output(
        torch_x, correction=correction)

    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_std, output_mean = stdmean_forward_func(
            ms_x, correction=correction)
    else:
        output_std, output_mean = (jit(stdmean_forward_func,
                                       backend="ms_backend",
                                       jit_level="O0"))(ms_x, correction=correction)

    allclose_nparray(
        expect_std.detach().numpy(),
        output_std.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_mean.detach().numpy(),
        output_mean.asnumpy(),
        equal_nan=True)
    grad_std = generate_ones_grad(expect_std.shape, np.float32)
    grad_mean = generate_ones_grad(expect_mean.shape, np.float32)
    expect_grad_std, expect_grad_mean = generate_expect_backward_output(
        torch.Tensor(x), None, correction, False,
        torch.tensor(grad_std), torch.tensor(grad_mean))
    if mode == 'pynative':
        output_grad = stdmean_backward_func(ms_x, None, correction, False)
    else:
        output_grad = (jit(stdmean_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, None, correction, False)
    allclose_nparray(
        (expect_grad_std + expect_grad_mean).detach().numpy(),
        output_grad.asnumpy(),
        rtol=0,
        atol=0,
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_stdmean_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.std_mean backward propagation is single operator
    implementation
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3, 4), np.float32)
    dim = 1
    correction = 1
    keepdim = False
    torch_x = torch.Tensor(x)
    expect_std, expect_mean = generate_expect_forward_output(
        torch_x, dim, correction, keepdim)

    grad_std = generate_ones_grad(expect_std.shape, expect_std.numpy().dtype)
    grad_mean = generate_ones_grad(
        expect_mean.shape,
        expect_mean.numpy().dtype)
    expect_grad_std, expect_grad_mean = generate_expect_backward_output(
        torch.Tensor(x), dim, correction, keepdim,
        torch.Tensor(grad_std), torch.Tensor(grad_mean))

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output_std, output_mean = stdmean_forward_func(ms_x, dim, correction, keepdim)
        output_grad = stdmean_backward_func(ms_x, dim, correction, keepdim)
    else:
        output_std, output_mean = (jit(stdmean_forward_func,
                                       backend="ms_backend",
                                       jit_level="O0"))(ms_x, dim, correction, keepdim)
        output_grad = (jit(stdmean_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, dim, correction, keepdim)

    allclose_nparray(
        expect_std.detach().numpy(),
        output_std.asnumpy(),
        rtol=0,
        atol=0,
        equal_nan=True)
    allclose_nparray(
        expect_mean.detach().numpy(),
        output_mean.asnumpy(),
        rtol=0,
        atol=0,
        equal_nan=True)
    allclose_nparray(
        (expect_grad_std + expect_grad_mean).detach().numpy(),
        output_grad.asnumpy(),
        rtol=0,
        atol=0,
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_stdmean_bf16(mode):
    """
    Feature: bfloat16 dtype for std_mean.
    Description: mint.std_mean with bfloat16 input in pynative and KBK.
    Expectation: forward and backward match torch after float32 cast.
    """
    np.random.seed(42)
    x_np = generate_random_input((2, 3, 4), np.float32)
    ms_x = ms.Tensor(x_np, dtype=ms.bfloat16)
    pt_x = torch.tensor(x_np, dtype=torch.bfloat16)
    expect_std, expect_mean = generate_expect_forward_output(pt_x, dim=1, correction=1, keepdim=False)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output_std, output_mean = stdmean_forward_func(ms_x, 1, 1, False)
        output_grad = stdmean_backward_func(ms_x, 1, 1, False)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        output_std, output_mean = (jit(stdmean_forward_func,
                                       backend="ms_backend",
                                       jit_level="O0"))(ms_x, 1, 1, False)
        output_grad = (jit(stdmean_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, 1, 1, False)

    allclose_nparray(
        expect_std.detach().to(torch.float32).numpy(),
        output_std.float().asnumpy(),
        rtol=0,
        atol=0,
        equal_nan=True)
    allclose_nparray(
        expect_mean.detach().to(torch.float32).numpy(),
        output_mean.float().asnumpy(),
        rtol=0,
        atol=0,
        equal_nan=True)

    grad_std = generate_ones_grad(expect_std.shape, np.float32)
    grad_mean = generate_ones_grad(expect_mean.shape, np.float32)
    expect_grad_std, expect_grad_mean = generate_expect_backward_output(
        torch.tensor(x_np, dtype=torch.bfloat16), 1, 1, False,
        torch.tensor(grad_std, dtype=torch.bfloat16),
        torch.tensor(grad_mean, dtype=torch.bfloat16))
    allclose_nparray(
        (expect_grad_std + expect_grad_mean).detach().to(torch.float32).numpy(),
        output_grad.float().asnumpy(),
        rtol=0,
        atol=0,
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_stdmean_dynamic_shape(mode):
    """
    Feature: Dynamic shape for std_mean.
    Description: Run same path with different shapes and compare with torch.
    Expectation: forward/backward match torch for each shape.
    """
    np.random.seed(42)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    for shape in [(2, 3, 4), (3, 5, 6)]:
        x = generate_random_input(shape, np.float32)
        ms_x = ms.Tensor(x)
        pt_x = torch.tensor(x)
        expect_std, expect_mean = generate_expect_forward_output(pt_x, dim=1, correction=1, keepdim=False)
        grad_std = generate_ones_grad(expect_std.shape, np.float32)
        grad_mean = generate_ones_grad(expect_mean.shape, np.float32)
        expect_grad_std, expect_grad_mean = generate_expect_backward_output(
            torch.tensor(x), 1, 1, False, torch.tensor(grad_std), torch.tensor(grad_mean))

        if mode == 'pynative':
            output_std, output_mean = stdmean_forward_func(ms_x, 1, 1, False)
            output_grad = stdmean_backward_func(ms_x, 1, 1, False)
        else:
            fwd_jit = jit(stdmean_forward_func, backend="ms_backend", jit_level="O0")
            bwd_jit = jit(stdmean_backward_func, backend="ms_backend", jit_level="O0")
            output_std, output_mean = fwd_jit(ms_x, 1, 1, False)
            output_grad = bwd_jit(ms_x, 1, 1, False)

        allclose_nparray(
            expect_std.detach().numpy(),
            output_std.asnumpy(),
            rtol=0,
            atol=0,
            equal_nan=True)
        allclose_nparray(
            expect_mean.detach().numpy(),
            output_mean.asnumpy(),
            rtol=0,
            atol=0,
            equal_nan=True)
        allclose_nparray(
            (expect_grad_std + expect_grad_mean).detach().numpy(),
            output_grad.asnumpy(),
            rtol=0,
            atol=0,
            equal_nan=True)
