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
""" adaptive_max_pool1d op test case """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore.nn import Cell
from mindspore import mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward
from tests.utils.grad import GradOfAllInputs
import torch


def generate_random_input(shape, dtype):
    """
    Generate random input data for testing

    Args:
        shape (tuple): Shape of the tensor to generate
        dtype: Data type of the tensor

    Returns:
        numpy.ndarray: Random tensor with specified shape and dtype
    """
    return np.random.uniform(-1, 1, shape).astype(dtype)


class MSNet(Cell):
    """MindSpore network for adaptive_max_pool1d operation using Cell interface"""

    def __init__(self, output_size, return_indices=False):
        """Initialize the MSNet."""
        super().__init__()
        self.pool = mint.nn.AdaptiveMaxPool1d(output_size, return_indices=return_indices)

    def construct(self, x):
        """Construct method for MSNet."""
        return self.pool(x)


class WrapperNet(Cell):
    """Wrapper network to extract the first output when return_indices=True for Grad computation"""

    def __init__(self, net):
        """Initialize the WrapperNet."""
        super().__init__()
        self.net = net

    def construct(self, x):
        """Construct method for WrapperNet."""
        out = self.net(x)
        if isinstance(out, tuple):
            return out[0]
        return out


class ComparatorModule():
    """Test module for comparing PyTorch and MindSpore implementations"""

    def __init__(self):
        """Initialize the test module"""
        self.grad_output_np = None

    def forward_pytorch_impl(self, x_pt, output_size, return_indices=False):
        """PyTorch forward implementation."""
        pool = torch.nn.AdaptiveMaxPool1d(output_size, return_indices=return_indices)
        out = pool(x_pt)
        return out

    def grad_pytorch_impl(self, x_pt, output_size, return_indices=False):
        """PyTorch gradient implementation."""
        x_pt.requires_grad = True
        pool = torch.nn.AdaptiveMaxPool1d(output_size, return_indices=return_indices)
        out = pool(x_pt)

        if return_indices:
            out = out[0]

        tmp = np.random.randn(*list(out.shape))
        self.grad_output_np = np.array(tmp, out.detach().numpy().dtype)
        grad_output_pt = torch.tensor(self.grad_output_np)

        out.backward(grad_output_pt)
        return x_pt.grad

    def forward_mindspore_impl(self, x_ms, output_size, return_indices=False):
        """MindSpore forward implementation."""
        net = MSNet(output_size, return_indices=return_indices)
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        out = net(x_ms)
        return out

    def grad_mindspore_impl(self, x_ms, output_size, return_indices=False):
        """MindSpore gradient implementation."""
        net = MSNet(output_size, return_indices=return_indices)
        net = WrapperNet(net)

        grad_output_ms = ms.tensor(self.grad_output_np)
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()

        if ms.get_context('mode') == ms.GRAPH_MODE:
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")

        grad = grad_net(x_ms, grad_output_ms)
        return grad[0]


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_adaptive_max_pool1d_standard(mode):
    """
    Feature: Standard forward and backward functionality test
    Description: Test basic functionality of mint.nn.AdaptiveMaxPool1d
    Expectation: Expect correct results
    """
    dtype = np.float32
    output_size = 4
    x_np = generate_random_input((2, 3, 5), dtype)
    x_ms = ms.tensor(x_np)
    x_pt = torch.tensor(x_np)

    test_module = ComparatorModule()

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_module.forward_pytorch_impl(x_pt, output_size)
    ms_output = test_module.forward_mindspore_impl(x_ms, output_size)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(x_pt, output_size)
        ms_grad = test_module.grad_mindspore_impl(x_ms, output_size)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_adaptive_max_pool1d_return_indices(mode):
    """
    Feature: Return indices functionality test
    Description: Test mint.nn.AdaptiveMaxPool1d when return_indices=True
    Expectation: Expect correct results for both output and indices
    """
    dtype = np.float32
    output_size = (3,)
    x_np = generate_random_input((2, 3, 6), dtype)
    x_ms = ms.tensor(x_np)
    x_pt = torch.tensor(x_np)

    test_module = ComparatorModule()

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect_out, expect_idx = test_module.forward_pytorch_impl(x_pt, output_size, return_indices=True)
    ms_out, ms_idx = test_module.forward_mindspore_impl(x_ms, output_size, return_indices=True)

    allclose_nparray(expect_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)
    allclose_nparray(expect_idx.detach().numpy(), ms_idx.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(x_pt, output_size, return_indices=True)
        ms_grad = test_module.grad_mindspore_impl(x_ms, output_size, return_indices=True)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_adaptive_max_pool1d_different_output_sizes(mode):
    """
    Feature: Different output sizes
    Description: Test mint.nn.AdaptiveMaxPool1d with output_size larger than input and output_size=1
    Expectation: Expect correct results
    """
    dtype = np.float32
    x_np = generate_random_input((2, 3, 4), dtype)
    test_module = ComparatorModule()

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    for out_size in [1, 5]:
        x_ms = ms.tensor(x_np)
        x_pt = torch.tensor(x_np)
        expect = test_module.forward_pytorch_impl(x_pt, out_size)
        ms_output = test_module.forward_mindspore_impl(x_ms, out_size)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

        if needs_backward(dtype):
            expect_grad = test_module.grad_pytorch_impl(x_pt, out_size)
            ms_grad = test_module.grad_mindspore_impl(x_ms, out_size)
            allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_adaptive_max_pool1d_all_dtypes(mode, dtype):
    """
    Feature: All supported data types test
    Description: Test mint.nn.AdaptiveMaxPool1d handling of supported types.
                 Note: PyTorch adaptive_max_pool1d only supports floating point.
    Expectation: Expect correct results
    """
    output_size = 3
    x_np = generate_random_input((2, 3, 5), dtype)
    x_ms = ms.tensor(x_np)
    x_pt = torch.tensor(x_np)

    test_module = ComparatorModule()

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_module.forward_pytorch_impl(x_pt, output_size)
    ms_output = test_module.forward_mindspore_impl(x_ms, output_size)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(x_pt, output_size)
        ms_grad = test_module.grad_mindspore_impl(x_ms, output_size)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_adaptive_max_pool1d_dims(mode):
    """
    Feature: 2D-3D tensor shape test
    Description: Test mint.nn.AdaptiveMaxPool1d handling of 2D to 3D tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    output_size = 2
    test_module = ComparatorModule()

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test 2D tensors (C, L)
    x_2d = generate_random_input((3, 5), dtype)
    expect_2d = test_module.forward_pytorch_impl(torch.tensor(x_2d), output_size)
    ms_output_2d = test_module.forward_mindspore_impl(ms.tensor(x_2d), output_size)
    allclose_nparray(expect_2d.detach().numpy(), ms_output_2d.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad_2d = test_module.grad_pytorch_impl(torch.tensor(x_2d), output_size)
        ms_grad_2d = test_module.grad_mindspore_impl(ms.tensor(x_2d), output_size)
        allclose_nparray(expect_grad_2d.detach().numpy(), ms_grad_2d.asnumpy(), equal_nan=True)

    # Test 3D tensors (N, C, L)
    x_3d = generate_random_input((2, 3, 5), dtype)
    expect_3d = test_module.forward_pytorch_impl(torch.tensor(x_3d), output_size)
    ms_output_3d = test_module.forward_mindspore_impl(ms.tensor(x_3d), output_size)
    allclose_nparray(expect_3d.detach().numpy(), ms_output_3d.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad_3d = test_module.grad_pytorch_impl(torch.tensor(x_3d), output_size)
        ms_grad_3d = test_module.grad_mindspore_impl(ms.tensor(x_3d), output_size)
        allclose_nparray(expect_grad_3d.detach().numpy(), ms_grad_3d.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_adaptive_max_pool1d_non_contiguous(mode):
    """
    Feature: Non-contiguous tensor test
    Description: Test mint.nn.AdaptiveMaxPool1d handling of non-contiguous tensors constructed via mint.transpose
    Expectation: Expect correct results
    """
    dtype = np.float32
    output_size = 3
    x_np = generate_random_input((2, 5, 4), dtype)

    x_ms = ms.tensor(x_np)
    x_ms = mint.transpose(x_ms, 1, 2)

    x_pt = torch.tensor(x_np)
    x_pt = torch.transpose(x_pt, 1, 2)

    test_module = ComparatorModule()

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_module.forward_pytorch_impl(x_pt, output_size)
    ms_output = test_module.forward_mindspore_impl(x_ms, output_size)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(x_pt, output_size)
        ms_grad = test_module.grad_mindspore_impl(x_ms, output_size)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_adaptive_max_pool1d_nan_inf(mode):
    """
    Feature: NaN and Inf test
    Description: Test mint.nn.AdaptiveMaxPool1d handling of inf and nan values
    Expectation: Expect correct results
    """
    dtype = np.float32
    output_size = 2
    x_np = np.array([[[1.0, np.nan, 3.0, 4.0], [5.0, 6.0, np.inf, 8.0]]], dtype=dtype)
    x_ms = ms.tensor(x_np)
    x_pt = torch.tensor(x_np)

    test_module = ComparatorModule()

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_module.forward_pytorch_impl(x_pt, output_size)
    ms_output = test_module.forward_mindspore_impl(x_ms, output_size)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(x_pt, output_size)
        ms_grad = test_module.grad_mindspore_impl(x_ms, output_size)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_adaptive_max_pool1d_functional(mode):
    """
    Feature: Functional interface test
    Description: Test mint.nn.functional.adaptive_max_pool1d
    Expectation: Expect correct results
    """
    dtype = np.float32
    output_size = 2
    x_np = generate_random_input((2, 3, 5), dtype)
    x_ms = ms.tensor(x_np)
    x_pt = torch.tensor(x_np)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = torch.nn.functional.adaptive_max_pool1d(x_pt, output_size)

    if mode == 'KBK':
        @jit(backend="ms_backend", jit_level="O0")
        def ms_func(x, out_size):
            return mint.nn.functional.adaptive_max_pool1d(x, out_size)
        ms_output = ms_func(x_ms, output_size)
    else:
        ms_output = mint.nn.functional.adaptive_max_pool1d(x_ms, output_size)

    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_adaptive_max_pool1d_vmap(mode, batch_size):
    """
    Feature: Vmap support test
    Description: Test mint.nn.AdaptiveMaxPool1d support for vmap execution with batched data
    Expectation: Expect correct results
    """
    dtype = np.float32
    output_size = 3
    x_np = generate_random_input((batch_size, 3, 5), dtype)
    x_ms = ms.tensor(x_np)
    x_pt = torch.tensor(x_np)

    def vmap_func(x):
        return mint.nn.functional.adaptive_max_pool1d(x, output_size)

    vmap_net = ms.vmap(vmap_func, in_axes=(0,), out_axes=0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        vmap_net = jit(vmap_net, backend="ms_backend", jit_level="O0")

    ms_out = vmap_net(x_ms)

    def pt_func(x):
        return torch.nn.functional.adaptive_max_pool1d(x, output_size)
    pt_out = torch.vmap(pt_func)(x_pt)

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        # Torch VMAP Backward
        x_pt_grad = torch.tensor(x_np, requires_grad=True)
        out_pt = torch.vmap(pt_func)(x_pt_grad)

        tmp = np.random.randn(*list(out_pt.shape))
        grad_output_np = np.array(tmp, out_pt.detach().numpy().dtype)
        out_pt.backward(torch.tensor(grad_output_np))

        # MindSpore VMAP Backward
        grad_net = GradOfAllInputs(vmap_net)
        grad_net.set_train()
        if mode == 'KBK':
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")

        ms_grad = grad_net(x_ms, ms.tensor(grad_output_np))

        allclose_nparray(x_pt_grad.grad.detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)
