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
""" nansum op test case """
# pylint: disable=unused-variable
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import nn, ops, mint, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate random input data for nansum operator tests."""
    if np.issubdtype(dtype, np.complexfloating):
        float_dtype = np.float32 if dtype == np.complex64 else np.float64
        real_part = np.random.uniform(-1, 1, shape).astype(float_dtype)
        imag_part = np.random.uniform(-1, 1, shape).astype(float_dtype)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-10, 11, shape).astype(dtype)
    if dtype == np.bool_:
        return np.random.choice([True, False], shape)
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values for operator testing."""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        if x.size > 0:
            x.reshape(-1)[0] = np.inf
            x.reshape(-1)[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        if x.size > 0:
            x.reshape(-1)[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "one":
        return np.ones(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def generate_expect_forward_output(x, dim=None, keepdim=False, dtype=None):
    """Generate test data."""
    return torch.nansum(x, dim=dim, keepdim=keepdim, dtype=dtype)


def generate_expect_backward_output(x, grad, dim=None, keepdim=False):
    """Generate test data."""
    x_leaf = x.clone().detach().requires_grad_(True)
    out = torch.nansum(x_leaf, dim=dim, keepdim=keepdim)
    out.backward(grad)
    dx = x_leaf.grad
    return dx


def nansum_forward_func(x, dim=None, keepdim=False, dtype=None):
    """MindSpore forward function wrapper."""
    kwargs = {}
    if dim is not None:
        kwargs["dim"] = dim
        kwargs["keepdim"] = keepdim
    if dtype is not None:
        kwargs["dtype"] = dtype
    return mint.nansum(x, **kwargs)


def nansum_backward_func(x, dim=None, keepdim=False):
    """MindSpore backward (grad) function wrapper."""
    def forward(x):
        """Helper function."""
        return nansum_forward_func(x, dim=dim, keepdim=keepdim)
    return ops.grad(forward, (0,))(x)


class NansumNet(nn.Cell):
    """Network wrapper for dynamic-shape forward test."""

    def __init__(self, dim, keepdim, dtype=None):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim
        self.dtype = dtype

    def construct(self, x):
        return nansum_forward_func(x, self.dim, self.keepdim, self.dtype)


class NansumGradNet(nn.Cell):
    """Network wrapper for dynamic-shape backward test."""

    def __init__(self, network):
        super().__init__()
        self.grad = ops.grad(network, (0,))

    def construct(self, x):
        return self.grad(x)


KBK_NANSUM_FORWARD = jit(nansum_forward_func, backend="ms_backend", jit_level="O0")
KBK_NANSUM_BACKWARD = jit(nansum_backward_func, backend="ms_backend", jit_level="O0")


def nansum_forward(mode, x, dim=None, keepdim=False, dtype=None):
    """Nansum forward wrapper."""
    if mode == 'pynative':
        return nansum_forward_func(x, dim=dim, keepdim=keepdim, dtype=dtype)
    return KBK_NANSUM_FORWARD(x, dim=dim, keepdim=keepdim, dtype=dtype)


def nansum_backward(mode, x, dim=None, keepdim=False):
    """Nansum backward wrapper."""
    if mode == 'pynative':
        return nansum_backward_func(x, dim=dim, keepdim=keepdim)
    return KBK_NANSUM_BACKWARD(x, dim=dim, keepdim=keepdim)


def _set_ms_mode(mode):
    """Helper function."""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def _check_nansum_forward_backward(torch_x, ms_x, dim, keepdim, mode):
    """Check nansum forward output and backward gradients against PyTorch reference."""
    expect = generate_expect_forward_output(torch_x, dim, keepdim)
    out = nansum_forward(mode, ms_x, dim, keepdim)
    allclose_nparray(expect.detach().numpy(), out.asnumpy(), rtol=0, atol=0, equal_nan=True)

    grad_np = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    grad = torch.tensor(grad_np)
    expect_grad = generate_expect_backward_output(torch_x, grad, dim, keepdim)
    out_grad = nansum_backward(mode, ms_x, dim, keepdim)
    expect_grad_np = expect_grad.detach().numpy()
    out_grad_np = out_grad.asnumpy()
    allclose_nparray(expect_grad_np, out_grad_np, rtol=0, atol=0, equal_nan=True)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_nansum_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function nansum.
    Expectation: expect correct result.
    """
    _set_ms_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    dim = (0, 1)
    torch_x = torch.tensor(x, dtype=torch.float32)
    ms_x = ms.Tensor(x)
    _check_nansum_forward_backward(torch_x, ms_x, dim, False, mode)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize(
    'shape',
    [(), (1,), (2, 3), (2, 3, 4), (2, 2, 3, 4), (2, 1, 2, 3, 4), (2, 1, 2, 2, 3, 4), (2, 1, 1, 2, 2, 3, 4),
     (2, 1, 1, 1, 2, 2, 3, 4)]
)
def test_nansum_dim_keepdim_coverage(mode, shape):
    """
    Feature: dimension and keepdim coverage for nansum.
    Description: test mint.nansum with dim=None/single dim/negative dim.
    Variations: keepdim True/False.
    Expectation: results match PyTorch implementation.
    """
    _set_ms_mode(mode)
    x_np = generate_random_input(shape, np.float32)
    dims = [None]
    if len(shape) > 0:
        dims.extend(list(range(len(shape))))
        dims.extend(list(range(-1, -len(shape) - 1, -1)))
    for dim in dims:
        keepdims = [False] if dim is None else [True, False]
        for keepdim in keepdims:
            torch_x = torch.tensor(x_np, dtype=torch.float32)
            ms_x = ms.Tensor(x_np)
            _check_nansum_forward_backward(torch_x, ms_x, dim, keepdim, mode)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_nansum_tuple_dim(mode):
    """
    Feature: tuple dim coverage for nansum.
    Description: test mint.nansum with tuple dims including unsorted dims.
    Expectation: results match PyTorch implementation.
    """
    _set_ms_mode(mode)
    x_np = generate_random_input((2, 3, 4, 5), np.float32)
    tuple_dims = [(0, 1), (1, 3), (3, 1), (-1, -3)]
    for dim in tuple_dims:
        for keepdim in [True, False]:
            torch_x = torch.tensor(x_np, dtype=torch.float32)
            ms_x = ms.Tensor(x_np)
            _check_nansum_forward_backward(torch_x, ms_x, dim, keepdim, mode)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize(
    'special_type',
    ['inf', 'nan', 'zero', 'one', 'large', 'small']
)
def test_nansum_special_values(mode, special_type):
    """
    Feature: special values coverage for nansum.
    Description: test mint.nansum with inf/nan/zero/one/large/small values.
    Expectation: results match PyTorch implementation.
    """
    _set_ms_mode(mode)
    x_np = generate_special_input((2, 3, 4), np.float32, special_type)
    dims = [None, 0, 1, -1]
    for dim in dims:
        keepdims = [False] if dim is None else [True, False]
        for keepdim in keepdims:
            torch_x = torch.tensor(x_np, dtype=torch.float32)
            ms_x = ms.Tensor(x_np)
            _check_nansum_forward_backward(torch_x, ms_x, dim, keepdim, mode)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_nansum_empty_tensor(mode):
    """
    Feature: empty tensor handling for nansum.
    Description: test mint.nansum with empty tensors over different dims.
    Variations: keepdim True/False.
    Expectation: results match PyTorch implementation.
    """
    _set_ms_mode(mode)
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x_np = generate_random_input(shape, np.float32)
        dims = [None]
        if len(shape) > 0:
            dims.extend(list(range(len(shape))))
            dims.extend(list(range(-1, -len(shape) - 1, -1)))
        for dim in dims:
            keepdims = [False] if dim is None else [True, False]
            for keepdim in keepdims:
                torch_x = torch.tensor(x_np, dtype=torch.float32)
                ms_x = ms.Tensor(x_np)
                _check_nansum_forward_backward(torch_x, ms_x, dim, keepdim, mode)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_nansum_non_contiguous(mode):
    """
    Feature: non-contiguous input support for nansum.
    Description: test mint.nansum on non-contiguous tensors.
    Expectation: results match PyTorch implementation.
    """
    _set_ms_mode(mode)
    x_np = generate_random_input((2, 3, 4), np.float32)
    pt_x = torch.tensor(x_np).transpose(0, 1)
    ms_x = mint.transpose(ms.Tensor(x_np), 0, 1)
    assert not pt_x.is_contiguous()
    assert not ms_x.is_contiguous()
    dims = [None, 0, 1, 2, -1]
    for dim in dims:
        keepdims = [False] if dim is None else [True, False]
        for keepdim in keepdims:
            _check_nansum_forward_backward(pt_x, ms_x, dim, keepdim, mode)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_nansum_bf16(mode):
    """
    Feature: Brain float16 test for nansum.
    Description: Test nansum with bfloat16.
    Expectation: Results match PyTorch implementation.
    """
    _set_ms_mode(mode)

    x = generate_random_input((4, 4), np.float32)
    x[0, 0] = np.nan

    ms_x = ms.Tensor(x, dtype=ms.bfloat16)
    pt_x = torch.tensor(x, dtype=torch.bfloat16)

    expected = torch.nansum(pt_x)
    output = nansum_forward(mode, ms_x)

    expected_float = expected.to(torch.float32)
    output_float = output.astype(ms.float32)
    allclose_nparray(expected_float.detach().numpy(), output_float.asnumpy(), rtol=0, atol=0)

    ms_x_f32 = ms.Tensor(x)
    output_grad = nansum_backward(mode, ms_x_f32)
    expected_grad = generate_expect_backward_output(
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(np.ones_like(expected_float.detach().numpy()), dtype=torch.float32)
    )
    allclose_nparray(expected_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_nansum_dynamic_shape(mode):
    """
    Feature: dynamic shape support for nansum.
    Description: test mint.nansum with dynamic-shape inputs in graph-compatible mode.
    Expectation: forward and backward results match PyTorch implementation.
    """
    _set_ms_mode(mode)
    dim = 1
    keepdim = True
    net = NansumNet(dim, keepdim)
    grad_net = NansumGradNet(net)
    x_dyn = ms.Tensor(shape=[None, None, 4], dtype=ms.float32)
    net.set_inputs(x_dyn)
    grad_net.set_inputs(x_dyn)

    for shape in [(2, 3, 4), (4, 5, 4)]:
        x_np = generate_random_input(shape, np.float32)
        torch_x = torch.tensor(x_np, dtype=torch.float32)
        ms_x = ms.Tensor(x_np)
        expect = generate_expect_forward_output(torch_x, dim, keepdim)
        out = net(ms_x)
        allclose_nparray(expect.detach().numpy(), out.asnumpy(), rtol=0, atol=0, equal_nan=True)

        grad_np = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
        expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad_np), dim, keepdim)
        out_grad = grad_net(ms_x)
        allclose_nparray(expect_grad.detach().numpy(), out_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative'])
@pytest.mark.parametrize('batch_size', [4, 8, 16, 32, 64, 128])
def test_nansum_vmap(mode, batch_size):
    """
    Feature: vmap support for nansum operator.
    Description: Test nansum with vmap for batch processing.
    Expectation: Results match PyTorch implementation.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x = generate_random_input((batch_size, 4, 4), np.float32)
    x[:, 0, 0] = np.nan

    def batched_forward(input_batch):
        return nansum_forward(mode, input_batch)

    vmap_forward = vmap(batched_forward, in_axes=0)
    output = vmap_forward(ms.Tensor(x))

    pt_x = torch.tensor(x)
    expected = torch.nansum(pt_x, dim=(1, 2))

    allclose_nparray(expected.detach().numpy(), output.asnumpy(), rtol=0, atol=0)

    def forward_fn(batch):
        return vmap_forward(batch).sum()
    vmap_backward = ops.grad(forward_fn, (0,))
    output_grad = vmap_backward(ms.Tensor(x))
    x_torch = torch.tensor(x)
    grad_np = np.ones((batch_size,), np.float32)
    expected_grad = generate_expect_backward_output(x_torch, torch.tensor(grad_np), dim=(1, 2))
    allclose_nparray(expected_grad.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0)
