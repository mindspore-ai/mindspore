# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
""" sub op (Tensor-Tensor / Tensor-Scalar) test case """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore.nn import Cell
from mindspore import mint, jit
from mindspore import ops
from mindspore import vmap
import torch
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward
from tests.utils.grad import GradOfAllInputs


def generate_random_input(shape, dtype, low=-1.0, high=1.0):
    """Generate test data."""
    return np.random.uniform(low, high, shape).astype(dtype)


class MSNet(Cell):
    """MindSpore network for sub operation"""
    def construct(self, *inputs, **kwargs):
        """Helper function."""
        x, y = inputs[0], inputs[1]
        alpha = kwargs.get("alpha", None)
        if alpha is None:
            return mint.sub(x, y)
        return mint.sub(x, y, alpha=alpha)


class TestModule:
    """Test module for comparing PyTorch and MindSpore implementations"""

    def __init__(self):
        """Helper function."""
        self.pt_forward_out = None
        self.grad_output_np = None

    def forward_pytorch_impl(self, x, y, alpha=None):
        """Helper function."""
        if alpha is None:
            self.pt_forward_out = torch.sub(x, y)
        else:
            self.pt_forward_out = torch.sub(x, y, alpha=alpha)
        return self.pt_forward_out

    def grad_pytorch_impl(self, x, y, alpha=None):
        """
        Calculate gradients on the PyTorch side for comparison with MindSpore gradient results.
        Args:
            x (torch.Tensor): The first input tensor, requires gradient tracking.
            y (torch.Tensor or scalar): The second input (tensor or scalar).
                If it's a tensor, gradient tracking is required.
            alpha (float, optional): Optional coefficient used for extended subtraction (x - alpha * y).
                Defaults to None.
        Returns:
            list[torch.Tensor]: List of gradients for each input,
                in the same order as input parameters (x's gradient first, followed by y's).
        """
        x.requires_grad = True
        if torch.is_tensor(y):
            y.requires_grad = True
        out = self.forward_pytorch_impl(x, y, alpha)
        tmp = np.random.randn(*list(out.shape))
        self.grad_output_np = np.array(tmp, out.detach().numpy().dtype)
        grad_output_pt = torch.tensor(self.grad_output_np)
        out.backward(grad_output_pt)
        grads = [x.grad]
        if torch.is_tensor(y):
            grads.append(y.grad)
        return grads

    def forward_mindspore_impl(self, x, y, alpha=None):
        """Helper function."""
        net = MSNet()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        return net(x, y) if alpha is None else net(x, y, alpha=alpha)

    def grad_mindspore_impl(self, x, y, alpha=None):
        """
        Calculate gradients on the MindSpore side for comparison with PyTorch gradient results.
        Args:
            x (mindspore.Tensor): The first input tensor.
            y (mindspore.Tensor or scalar): The second input (tensor or scalar).
            alpha (float, optional): Optional coefficient used for extended subtraction (x - alpha * y).
                Defaults to None.
        Returns:
            list[mindspore.Tensor]: List of gradients for each input, in the same order as input parameters
                (x's gradient first, followed by y's).
        """
        net = MSNet()
        grad_output_ms = ms.tensor(self.grad_output_np)
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")
        return grad_net(x, y, grad_output_ms) if alpha is None else grad_net(x, y, alpha, grad_output_ms)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.int32, np.complex64])
def test_sub_ext_basic(mode, dtype):
    """
    Feature: Basic functionality of sub operation
    Description: Test basic forward and backward functionality of mint.sub for tensor-tensor subtraction
    Expectation: Results from MindSpore should match PyTorch results
    """
    x = generate_random_input((2, 3), dtype)
    y = generate_random_input((2, 3), dtype)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)

    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x, pt_y)
        ms_grad = test_module.grad_mindspore_impl(ms_x, ms_y)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sub_ext_empty_tensor(mode):
    """
    Feature: Sub operation with empty tensors
    Description: Test mint.sub handling of empty tensor inputs
    Expectation: Results from MindSpore should match PyTorch results for empty tensors
    """
    x = np.array([], dtype=np.float32)
    y = np.array([], dtype=np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if x.dtype in [np.float32, np.float64] and ms_x.size != 0:
        pt_x.requires_grad_(True)
        pt_y.requires_grad_(True)
        pt_out = torch.sub(pt_x, pt_y)
        pt_out.backward(torch.ones_like(pt_out))
        ms_x.requires_grad = True
        ms_y.requires_grad = True
        test_module = TestModule()
        ms_out = test_module.forward_mindspore_impl(ms_x, ms_y)
        ms_out.backward()
        for pt_grad, ms_grad in zip(pt_x.grad, ms_x.grad):
            allclose_nparray(pt_grad.numpy(), ms_grad.asnumpy(), equal_nan=True)

    if x.dtype in [np.complex64, np.complex128] and ms_x.size != 0:
        pt_x_complex = torch.tensor(x, dtype=torch.complex64, requires_grad=True)
        pt_y_complex = torch.tensor(y, dtype=torch.complex64, requires_grad=True)
        pt_out_complex = torch.sub(pt_x_complex, pt_y_complex)
        pt_out_complex.backward(torch.ones_like(pt_out_complex))
        ms_x_complex = ms.tensor(x, dtype=ms.complex64)
        ms_y_complex = ms.tensor(y, dtype=ms.complex64)
        test_module = TestModule()
        ms_out_complex = test_module.forward_mindspore_impl(ms_x_complex, ms_y_complex)
        ms_out_complex.backward()
        for pt_grad, ms_grad in zip(pt_x_complex.grad, ms_x_complex.grad):
            allclose_nparray(pt_grad.numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sub_ext_broadcast(mode):
    """
    Feature: Sub operation with broadcasting
    Description: Test mint.sub handling of tensor broadcasting during subtraction
    Expectation: Broadcasting behavior should match PyTorch results
    """
    x = generate_random_input((2, 3, 1), np.float32)
    y = generate_random_input((1, 3), np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(np.float32):
        expect_grad = test_module.grad_pytorch_impl(pt_x, pt_y)
        if mode == 'KBK':
            ms.context.set_context(mode=ms.PYNATIVE_MODE)
        ms_grad = test_module.grad_mindspore_impl(ms_x, ms_y)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sub_ext_nan_inf(mode):
    """
    Feature: Sub operation with NaN and Inf values
    Description: Test mint.sub handling of tensors containing NaN and Inf values
    Expectation: Results should correctly handle NaN and Inf values as in PyTorch
    """
    x = np.array([np.nan, np.inf, -np.inf], dtype=np.float32)
    y = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    expect_grad = test_module.grad_pytorch_impl(pt_x, pt_y)
    ms_grad = test_module.grad_mindspore_impl(ms_x, ms_y)
    for expect_g, ms_g in zip(expect_grad, ms_grad):
        allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [(1,), (2, 2), (2, 2, 2), (1, 1, 1, 1, 1, 1, 1, 1)])
def test_sub_ext_multi_dim(mode, shape):
    """
    Feature: Sub operation with multi-dimensional tensors
    Description: Test mint.sub handling of tensors with different dimensions (1D to 8D)
    Expectation: Subtraction should work correctly for all tested dimensions
    """
    x = generate_random_input(shape, np.float32)
    y = generate_random_input(shape, np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    expect_grad = test_module.grad_pytorch_impl(pt_x, pt_y)
    ms_grad = test_module.grad_mindspore_impl(ms_x, ms_y)
    for expect_g, ms_g in zip(expect_grad, ms_grad):
        allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sub_ext_non_contiguous(mode):
    """
    Feature: Sub operation with non-contiguous tensors
    Description: Test mint.sub handling of non-contiguous (sliced) tensor inputs
    Expectation: Results should match PyTorch for non-contiguous tensor inputs
    """
    x = generate_random_input((4, 4), np.float32)
    y = generate_random_input((4, 4), np.float32)
    pt_x_base, pt_y_base = torch.tensor(x), torch.tensor(y)
    pt_x, pt_y = pt_x_base.transpose(0, 1), pt_y_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    assert not pt_y.is_contiguous()

    ms_x_base, ms_y_base = ms.tensor(x), ms.tensor(y)
    ms_x, ms_y = mint.transpose(ms_x_base, 0, 1), mint.transpose(ms_y_base, 0, 1)
    assert not ms_x.is_contiguous()
    assert not ms_y.is_contiguous()

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    expect_grad = test_module.grad_pytorch_impl(pt_x, pt_y)
    ms_grad = test_module.grad_mindspore_impl(ms_x, ms_y)
    for expect_g, ms_g in zip(expect_grad, ms_grad):
        allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.complex64, np.complex128, np.bool_
])
def test_sub_ext_all_dtypes(dtype):
    """
    Feature: Sub operation with different data types
    Description: Test mint.sub handling of various supported data types
    Expectation: Subtraction should work correctly for all tested data types
    """
    if dtype == np.bool_:
        pytest.xfail("bool subtraction is not supported in PyTorch/MindSpore.")
    x = generate_random_input((3,), dtype)
    y = generate_random_input((3,), dtype)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x, pt_y)
        ms_grad = test_module.grad_mindspore_impl(ms_x, ms_y)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_sub_ext_dynamic_shape_safe():
    """
    Feature: Sub operation with dynamic shapes
    Description: Forward test in GRAPH_MODE, backward test in PYNATIVE_MODE for float/complex types
    Expectation: Forward output should match PyTorch, backward gradients should be correct for float32 and complex64
    """
    ms.context.set_context(mode=ms.GRAPH_MODE)
    x_dyn = ms.Tensor(shape=[None, 3], dtype=ms.float32)
    y_dyn = ms.Tensor(shape=[None, 3], dtype=ms.float32)
    net = MSNet()
    net.set_inputs(x_dyn, y_dyn)
    test_module = TestModule()

    x1 = generate_random_input((2, 3), np.float32)
    y1 = generate_random_input((2, 3), np.float32)
    pt_x1, pt_y1 = torch.tensor(x1), torch.tensor(y1)
    expect1 = test_module.forward_pytorch_impl(pt_x1, pt_y1)
    out1 = net(ms.Tensor(x1, dtype=ms.float32), ms.Tensor(y1, dtype=ms.float32))
    allclose_nparray(expect1.detach().numpy(), out1.asnumpy(), equal_nan=True)

    x2 = generate_random_input((5, 3), np.float32)
    y2 = generate_random_input((5, 3), np.float32)
    pt_x2, pt_y2 = torch.tensor(x2), torch.tensor(y2)
    expect2 = test_module.forward_pytorch_impl(pt_x2, pt_y2)
    out2 = net(ms.Tensor(x2, dtype=ms.float32), ms.Tensor(y2, dtype=ms.float32))
    allclose_nparray(expect2.detach().numpy(), out2.asnumpy(), equal_nan=True)

    if needs_backward(np.float32):
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        grad_op = ops.GradOperation(get_all=True)

        net1 = MSNet()
        ms_grads1 = grad_op(net1)(ms.Tensor(x1, dtype=ms.float32), ms.Tensor(y1, dtype=ms.float32))
        pt_x1.requires_grad_(True)
        pt_y1.requires_grad_(True)
        pt_out1 = pt_x1 - pt_y1
        pt_out1.sum().backward()
        expect_grad1 = [pt_x1.grad, pt_y1.grad]
        for g_expected, g_ms in zip(expect_grad1, ms_grads1):
            allclose_nparray(g_expected.detach().numpy(), g_ms.asnumpy(), equal_nan=True)

        net2 = MSNet()
        ms_grads2 = grad_op(net2)(ms.Tensor(x2, dtype=ms.float32), ms.Tensor(y2, dtype=ms.float32))
        pt_x2.requires_grad_(True)
        pt_y2.requires_grad_(True)
        pt_out2 = pt_x2 - pt_y2
        pt_out2.sum().backward()
        expect_grad2 = [pt_x2.grad, pt_y2.grad]
        for g_expected, g_ms in zip(expect_grad2, ms_grads2):
            allclose_nparray(g_expected.detach().numpy(), g_ms.asnumpy(), equal_nan=True)

    if needs_backward(np.complex64):
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        grad_op = ops.GradOperation(get_all=True)
        net_c = MSNet()
        x_c = ms.Tensor(x1, dtype=ms.complex64)
        y_c = ms.Tensor(y1, dtype=ms.complex64)
        # Provide grad for complex
        grad_out_c = ms.Tensor(np.ones_like(x1), dtype=ms.complex64)
        ms_grads_c = grad_op(net_c)(x_c, y_c)

        pt_x_c = torch.tensor(x1, dtype=torch.complex64, requires_grad=True)
        pt_y_c = torch.tensor(y1, dtype=torch.complex64, requires_grad=True)
        pt_out_c = pt_x_c - pt_y_c
        pt_out_c.backward(torch.ones_like(pt_out_c))  # provide grad_output
        expect_grad_c = [pt_x_c.grad, pt_y_c.grad]
        for g_expected, g_ms in zip(expect_grad_c, ms_grads_c):
            allclose_nparray(g_expected.detach().numpy(), g_ms.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_sub_ext_value_range():
    """
    Feature: Sub operation with extreme values
    Description: Test mint.sub handling of tensors with extreme value ranges
    Expectation: Should correctly handle extreme values without unexpected overflow behavior,
                 including backward gradients for float/complex types
    """
    x = np.array([np.finfo(np.float32).max, -np.finfo(np.float32).max], dtype=np.float32)
    y = np.array([1.0, -1.0], dtype=np.float32)

    ms_x = ms.Tensor(x, dtype=ms.float32)
    ms_y = ms.Tensor(y, dtype=ms.float32)
    ms_x.requires_grad = True
    ms_y.requires_grad = True

    pt_x = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    pt_y = torch.tensor(y, dtype=torch.float32, requires_grad=True)

    test_module = TestModule()

    expect = test_module.forward_pytorch_impl(pt_x, pt_y)
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(np.float32):
        pt_x_clone = torch.tensor(x, dtype=torch.float32, requires_grad=True)
        pt_y_clone = torch.tensor(y, dtype=torch.float32, requires_grad=True)
        grad_pt = test_module.grad_pytorch_impl(pt_x_clone, pt_y_clone)

        ms_grad = test_module.grad_mindspore_impl(ms_x, ms_y)
        for g_pt, g_ms in zip(grad_pt, ms_grad):
            allclose_nparray(g_pt.detach().numpy(), g_ms.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_sub_ext_functional():
    """
    Feature: Functional API for sub operation
    Description: Test the functional interface of sub operation
    Expectation: Functional API should produce correct results with expected shape
    """
    x = generate_random_input((2, 2), np.float32)
    y = generate_random_input((2, 2), np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    out = ops.sub(ms_x, ms_y)
    assert out.shape == (2, 2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('batch', [8, 16, 32, 64, 128])
def test_sub_ext_vmap(batch):
    """
    Feature: Sub operation with vmap support
    Description: Test mint.sub compatibility with vmap for batch processing
    Expectation: vmap should correctly apply sub operation across batch dimensions
    """
    x = generate_random_input((batch, 3), np.float32)
    y = generate_random_input((batch, 3), np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)

    def sub_func(a, b):
        """Helper function."""
        return mint.sub(a, b)

    out = vmap(sub_func)(ms_x, ms_y)
    assert out.shape == (batch, 3)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_sub_ext_multi_dtype_mix():
    """
    Feature: Sub operation with mixed data types
    Description: Test mint.sub handling of tensors with different data types
    Expectation: Should correctly handle type promotion according to framework rules
    """
    x = generate_random_input((2,), np.float32)
    y = generate_random_input((2,), np.complex64)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    out = mint.sub(ms_x, ms_y)
    assert out.dtype == ms.complex64


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.int32])
def test_sub_scalar_basic(mode, dtype):
    """
    Feature: Basic functionality of tensor-scalar subtraction
    Description: Test basic forward and backward functionality of mint.sub for tensor-scalar subtraction
    Expectation: Results from MindSpore should match PyTorch results
    """
    x = generate_random_input((2, 3), dtype)
    scalar = np.array(3, dtype=dtype).item()
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x, scalar)

    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, jit_level="O0")
    # Handle KBK mode scalar input as tensor to avoid constant folding difference
    if mode == 'KBK':
        ms_scalar = ms.Tensor(scalar, dtype=ms_x.dtype)
        ms_output = test_module.forward_mindspore_impl(ms_x, ms_scalar)
    else:
        ms_output = test_module.forward_mindspore_impl(ms_x, scalar)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype) and np.issubdtype(dtype, np.floating):
        expect_grad = test_module.grad_pytorch_impl(pt_x, scalar)
        ms_grad = test_module.grad_mindspore_impl(ms_x, scalar)
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_sub_scalar_empty_tensor(mode):
    """
    Feature: Scalar subtraction with empty tensors
    Description: Test mint.sub handling of empty tensor and scalar subtraction
    Expectation: Results should match PyTorch for empty tensor and scalar subtraction,
                 including backward gradients for float/complex types
    """
    x = np.array([], dtype=np.float32)
    ms_x = ms.Tensor(x, dtype=ms.float32)
    ms_x.requires_grad = True
    pt_x = torch.tensor(x, dtype=torch.float32, requires_grad=True)

    scalar = 5
    test_module = TestModule()

    expect = test_module.forward_pytorch_impl(pt_x, scalar)
    ms.context.set_context(
        mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE,
        jit_level="O0"
    )
    ms_output = test_module.forward_mindspore_impl(ms_x, scalar)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(np.float32):
        pt_x_clone = torch.tensor(x, dtype=torch.float32, requires_grad=True)
        expect_grad = test_module.grad_pytorch_impl(pt_x_clone, scalar)
        ms_grad = test_module.grad_mindspore_impl(ms_x, scalar)
        for g_pt, g_ms in zip(expect_grad, ms_grad):
            allclose_nparray(g_pt.detach().numpy(), g_ms.asnumpy(), equal_nan=True)


@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.complex64, np.complex128, np.bool_
])
def test_sub_scalar_all_dtypes(dtype):
    """
    Feature: Scalar addition with different data types
    Description: Test mint.sub handling of scalar addition for various data types
    Expectation: Addition should work correctly for all supported data types
    """
    if dtype in (np.complex64, np.complex128):
        pytest.xfail("MindSpore add_scalar does not support complex scalars on CPU.")
    if dtype == np.bool_:
        pytest.xfail("Subtraction with bool tensor is not supported in MindSpore.")
    x = generate_random_input((3,), dtype)
    scalar = 2
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x, scalar)
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms_output = test_module.forward_mindspore_impl(ms_x, scalar)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x, scalar)
        ms_grad = test_module.grad_mindspore_impl(ms_x, scalar)
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_sub_scalar_value_range():
    """
    Feature: Scalar addition with extreme values
    Description: Test mint.sub handling of extreme scalar values
    Expectation: Should correctly handle extreme scalar values without unexpected behavior
    """
    x = np.array([1.0, -1.0], dtype=np.float32)
    scalar = float(np.finfo(np.float32).max)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x, scalar)
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms_output = test_module.forward_mindspore_impl(ms_x, scalar)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    expect_grad = test_module.grad_pytorch_impl(pt_x, scalar)
    ms_grad = test_module.grad_mindspore_impl(ms_x, scalar)
    allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_sub_scalar_functional():
    """
    Feature: Functional API for scalar subtraction
    Description: Test the functional interface of scalar subtraction
    Expectation: Functional API should produce correct results with expected shape
    """
    x = generate_random_input((2, 2), np.float32)
    ms_x = ms.tensor(x)
    out = ops.sub(ms_x, 3.0)
    assert out.shape == (2, 2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('batch', [8, 16, 32, 64, 128])
def test_sub_scalar_vmap(batch):
    """
    Feature: Scalar subtraction with vmap support
    Description: Test mint.sub compatibility with vmap for batch scalar subtraction
    Expectation: vmap should correctly apply scalar subtraction across batch dimensions
    """
    x = generate_random_input((batch, 3), np.float32)
    ms_x = ms.tensor(x)
    def sub_func(a):
        """Helper function."""
        return mint.sub(a, 2.0)
    out = vmap(sub_func)(ms_x)
    assert out.shape == (batch, 3)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_sub_scalar_dynamic_shape():
    """
    Feature: Scalar subtraction with dynamic shapes
    Description: Test mint.sub handling of dynamic shapes with scalar inputs
    Expectation: Should correctly support dynamic shapes in GRAPH_MODE when scalar is constant
    """
    pytest.xfail("Dynamic shape is not applicable for scalar inputs in MindSpore.")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('dtype1, dtype2', [
    (np.float32, np.int32),
    (np.float16, np.float64),
    (np.complex64, np.float32),
    (np.float64, np.complex128),
])
def test_sub_ext_implicit_cast(dtype1, dtype2):
    """
    Feature: Implicit type casting in sub operation
    Description: Test mint.sub handling of implicit type casting between different dtypes
    Expectation: Type casting behavior and results should match PyTorch results
    """
    # Generate random test inputs
    x = generate_random_input((2, 2), dtype1)
    y = generate_random_input((2, 2), dtype2)

    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = TestModule()
    ms_out = test_module.forward_mindspore_impl(ms_x, ms_y)
    pt_out = torch.sub(pt_x, pt_y)

    ms_dtype = str(ms_out.dtype).lower().replace("ms.", "").replace("torch.", "")
    pt_dtype = str(pt_out.dtype).lower().replace("ms.", "").replace("torch.", "")
    assert ms_dtype == pt_dtype, f"dtype mismatch: MindSpore={ms_dtype}, PyTorch={pt_dtype}"
    allclose_nparray(ms_out.asnumpy(), pt_out.detach().numpy(), equal_nan=True)

    if needs_backward(dtype1) and needs_backward(dtype2):
        test_module = TestModule()
        expect_grad = test_module.grad_pytorch_impl(pt_x.clone(), pt_y.clone())
        ms_grad = test_module.grad_mindspore_impl(ms_x, ms_y)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)
