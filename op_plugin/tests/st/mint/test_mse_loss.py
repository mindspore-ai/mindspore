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
""" mse_loss op test case """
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
import torch.nn.functional as F


def generate_random_input(shape, dtype):
    """
    Generate random input data for testing
    """
    if np.issubdtype(dtype, np.bool_):
        return np.random.choice([True, False], size=shape)
    if np.issubdtype(dtype, np.complexfloating):
        real = np.random.uniform(-1, 1, shape).astype(np.float32)
        imag = np.random.uniform(-1, 1, shape).astype(np.float32)
        return (real + 1j * imag).astype(dtype)
    return np.random.uniform(-1, 1, shape).astype(dtype)


class MSNet(Cell):
    """MindSpore network for mse_loss operation"""

    def construct(self, input_tensor, target_tensor, reduction):
        out = mint.nn.functional.mse_loss(input_tensor, target_tensor, reduction=reduction)
        return out


class TestModule():
    """Test module for comparing PyTorch and MindSpore implementations"""

    def __init__(self):
        """Initialize the test module"""
        self.pt_forward_out = None
        self.grad_output_np = None

    def forward_pytorch_impl(self, pt_input, pt_target, reduction='mean'):
        """PyTorch forward implementation"""
        self.pt_forward_out = F.mse_loss(pt_input, pt_target, reduction=reduction)
        return self.pt_forward_out

    def grad_pytorch_impl(self, pt_input, pt_target, reduction='mean'):
        """PyTorch gradient implementation"""
        pt_input.requires_grad = True
        pt_target.requires_grad = True
        out = F.mse_loss(pt_input, pt_target, reduction=reduction)

        tmp = np.random.randn(*list(self.pt_forward_out.shape))
        self.grad_output_np = np.array(tmp, self.pt_forward_out.detach().numpy().dtype)
        grad_output_pt = torch.tensor(self.grad_output_np)

        out.backward(grad_output_pt)
        grads = [pt_input.grad, pt_target.grad]
        return grads

    def forward_mindspore_impl(self, ms_input, ms_target, reduction='mean'):
        """MindSpore forward implementation"""
        net = MSNet()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        out = net(ms_input, ms_target, reduction)
        return out

    def grad_mindspore_impl(self, ms_input, ms_target, reduction='mean'):
        """MindSpore gradient implementation"""
        net = MSNet()
        grad_output_ms = ms.tensor(self.grad_output_np)
        grad_net = GradOfAllInputs(net, sens_param=True)
        grad_net.set_train()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")
        grad = grad_net(ms_input, ms_target, reduction, grad_output_ms)
        return list(grad)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mse_loss_standard(mode):
    """
    Feature: Standard forward and backward functionality test
    Description: Test standard forward and backward computation of mse_loss
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    y = generate_random_input((2, 3, 4), dtype)
    ms_input, ms_target = ms.tensor(x), ms.tensor(y)
    pt_input, pt_target = torch.tensor(x), torch.tensor(y)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_input, pt_target, 'mean')

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_input, ms_target, 'mean')
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, pt_target, 'mean')
        ms_grad = test_module.grad_mindspore_impl(ms_input, ms_target, 'mean')
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('reduction', ['mean', 'none', 'sum'])
def test_mse_loss_reductions(mode, reduction):
    """
    Feature: Different reduction test
    Description: Test mse_loss computation with different reduction modes
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((4, 5), dtype)
    y = generate_random_input((4, 5), dtype)
    ms_input, ms_target = ms.tensor(x), ms.tensor(y)
    pt_input, pt_target = torch.tensor(x), torch.tensor(y)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_input, pt_target, reduction)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_input, ms_target, reduction)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, pt_target, reduction)
        ms_grad = test_module.grad_mindspore_impl(ms_input, ms_target, reduction)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),                     # 0D
    (4,),                   # 1D
    (2, 3),                 # 2D
    (2, 3, 4),              # 3D
    (2, 2, 3, 4),           # 4D
    (2, 1, 2, 1, 2),        # 5D
    (1, 2, 1, 2, 1, 2),     # 6D
    (2, 1, 2, 1, 2, 1, 2),  # 7D
    (1, 1, 2, 1, 2, 1, 2, 2)# 8D
])
def test_mse_loss_dims_0d_to_8d(mode, shape):
    """
    Feature: 0D-8D tensor input test
    Description: Test mse_loss on 0D to 8D input shapes
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input(shape, dtype)
    y = generate_random_input(shape, dtype)
    ms_input, ms_target = ms.tensor(x), ms.tensor(y)
    pt_input, pt_target = torch.tensor(x), torch.tensor(y)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_input, pt_target, 'mean')

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_input, ms_target, 'mean')
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, pt_target, 'mean')
        ms_grad = test_module.grad_mindspore_impl(ms_input, ms_target, 'mean')
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mse_loss_different_dtypes(mode, dtype):
    """
    Feature: All data types test
    Description: Test mse_loss computation on all supported data types
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3), dtype)
    y = generate_random_input((2, 3), dtype)
    ms_input, ms_target = ms.tensor(x), ms.tensor(y)
    pt_input, pt_target = torch.tensor(x), torch.tensor(y)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_input, pt_target, 'mean')

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_input, ms_target, 'mean')
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, pt_target, 'mean')
        ms_grad = test_module.grad_mindspore_impl(ms_input, ms_target, 'mean')
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mse_loss_broadcasting(mode):
    """
    Feature: Broadcasting test
    Description: Test mse_loss with broadcasting shape mismatch inputs
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((4, 1, 5), dtype)
    y = generate_random_input((1, 3, 5), dtype)
    ms_input, ms_target = ms.tensor(x), ms.tensor(y)
    pt_input, pt_target = torch.tensor(x), torch.tensor(y)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_input, pt_target, 'mean')

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_input, ms_target, 'mean')
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, pt_target, 'mean')
        ms_grad = test_module.grad_mindspore_impl(ms_input, ms_target, 'mean')
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mse_loss_empty_tensor(mode):
    """
    Feature: Empty tensor input test
    Description: Test mse_loss computation on empty tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 0, 3), dtype)
    y = generate_random_input((2, 0, 3), dtype)
    ms_input, ms_target = ms.tensor(x), ms.tensor(y)
    pt_input, pt_target = torch.tensor(x), torch.tensor(y)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_input, pt_target, 'sum')

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_input, ms_target, 'sum')
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, pt_target, 'sum')
        ms_grad = test_module.grad_mindspore_impl(ms_input, ms_target, 'sum')
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mse_loss_nan_inf(mode):
    """
    Feature: NaN and Inf values test
    Description: Test mse_loss handling of nan and inf extreme values
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=dtype)
    y = np.array([[5.0, 6.0], [np.inf, 8.0]], dtype=dtype)
    ms_input, ms_target = ms.tensor(x), ms.tensor(y)
    pt_input, pt_target = torch.tensor(x), torch.tensor(y)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_input, pt_target, 'none')

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_input, ms_target, 'none')
    np.testing.assert_allclose(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, pt_target, 'none')
        ms_grad = test_module.grad_mindspore_impl(ms_input, ms_target, 'none')
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            np.testing.assert_allclose(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mse_loss_contiguous(mode):
    """
    Feature: Non-contiguous tensor input test
    Description: Test mse_loss handling of non-contiguous tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_base_np = np.random.randn(2, 4, 3).astype(np.float32)
    y_base_np = np.random.randn(2, 4, 3).astype(np.float32)

    ms_input_base = ms.Tensor(x_base_np)
    ms_target_base = ms.Tensor(y_base_np)
    ms_input = mint.transpose(ms_input_base, 1, 2)
    ms_target = mint.transpose(ms_target_base, 1, 2)

    pt_input_base = torch.tensor(x_base_np)
    pt_target_base = torch.tensor(y_base_np)
    pt_input = torch.transpose(pt_input_base, 1, 2)
    pt_target = torch.transpose(pt_target_base, 1, 2)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_input, pt_target, 'mean')
    ms_output = test_module.forward_mindspore_impl(ms_input, ms_target, 'mean')
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, pt_target, 'mean')
        ms_grad = test_module.grad_mindspore_impl(ms_input, ms_target, 'mean')
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_mse_loss_vmap_support(mode, batch_size):
    """
    Feature: Vmap support test
    Description: Test mse_loss computation with vmap in multiple batch sizes
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((batch_size, 2, 3), dtype)
    y = generate_random_input((batch_size, 2, 3), dtype)
    ms_input, ms_target = ms.Tensor(x), ms.Tensor(y)
    pt_input = torch.tensor(x, requires_grad=True)
    pt_target = torch.tensor(y, requires_grad=True)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    def forward_func(in_x, in_y):
        return mint.nn.functional.mse_loss(in_x, in_y, reduction='none')

    vmap_forward = ms.vmap(forward_func, in_axes=(0, 0), out_axes=0)

    if ms.get_context('mode') == ms.GRAPH_MODE:
        vmap_forward = jit(vmap_forward, backend="ms_backend", jit_level="O0")

    ms_output = vmap_forward(ms_input, ms_target)
    pt_output = F.mse_loss(pt_input, pt_target, reduction='none')
    allclose_nparray(pt_output.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        tmp = np.random.randn(*list(pt_output.shape))
        grad_output_np = np.array(tmp, pt_output.detach().numpy().dtype)
        grad_output_pt = torch.tensor(grad_output_np)
        pt_output.backward(grad_output_pt)

        grad_output_ms = ms.Tensor(grad_output_np)
        grad_fn = ms.grad(forward_func, grad_position=(0, 1), sens_param=True)
        vmap_grad_fn = ms.vmap(grad_fn, in_axes=(0, 0, 0), out_axes=(0, 0))

        if ms.get_context('mode') == ms.GRAPH_MODE:
            vmap_grad_fn = jit(vmap_grad_fn, backend="ms_backend", jit_level="O0")

        ms_grad = vmap_grad_fn(ms_input, ms_target, grad_output_ms)

        allclose_nparray(pt_input.grad.detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)
        allclose_nparray(pt_target.grad.detach().numpy(), ms_grad[1].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mse_loss_input_range_validation(mode):
    """
    Feature: Input range validation test
    Description: Test mse_loss validation of extreme input value ranges
    Expectation: Expect correct results
    """
    dtype = np.float32
    x_large = np.array([[1e15, -1e15], [1e10, -1e10]], dtype=dtype)
    y_large = np.array([[2e15, -2e15], [2e10, -2e10]], dtype=dtype)
    ms_input = ms.Tensor(x_large)
    ms_target = ms.Tensor(y_large)
    pt_input = torch.tensor(x_large)
    pt_target = torch.tensor(y_large)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_input, pt_target, 'mean')

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_input, ms_target, 'mean')
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, pt_target, 'mean')
        ms_grad = test_module.grad_mindspore_impl(ms_input, ms_target, 'mean')
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)
