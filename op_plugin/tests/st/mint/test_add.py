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
# pylint: disable=unused-variable
""" add op test case """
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
    """MindSpore network for add operation"""
    def construct(self, *inputs, **kwargs):
        """Helper function."""
        x, y = inputs[0], inputs[1]
        alpha = kwargs.get("alpha", None)
        if alpha is None:
            return mint.add(x, y)
        return mint.add(x, y, alpha=alpha)


class TestModule:
    """Test module for comparing PyTorch and MindSpore implementations"""

    def __init__(self):
        """Helper function."""
        self.pt_forward_out = None
        self.grad_output_np = None

    def forward_pytorch_impl(self, x, y, alpha=None):
        """Helper function."""
        if alpha is None:
            self.pt_forward_out = torch.add(x, y)
        else:
            self.pt_forward_out = torch.add(x, y, alpha=alpha)
        return self.pt_forward_out

    def grad_pytorch_impl(self, x, y, alpha=None):
        """
        Calculate gradients on the PyTorch side for comparison with MindSpore gradient results.
        Args:
            x (torch.Tensor): The first input tensor, requires gradient tracking.
            y (torch.Tensor or scalar): The second input (tensor or scalar).
            If it's a tensor, gradient tracking is required.
            alpha (float, optional): Optional coefficient used for extended addition (x + alpha * y).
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
        return net(x, y) if alpha is None else net(x, y, alpha)

    def grad_mindspore_impl(self, x, y, alpha=None):
        """
        Calculate gradients on the MindSpore side for comparison with PyTorch gradient results.
        Args:
            x (mindspore.Tensor): The first input tensor.
            y (mindspore.Tensor or scalar): The second input (tensor or scalar).
            alpha (float, optional): Optional coefficient used for extended addition (x + alpha * y).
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
def test_add_ext_basic(mode, dtype):
    """
    Feature: Basic functionality of add operation
    Description: Test basic forward and backward functionality of mint.add for tensor-tensor addition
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
def test_add_ext_empty_tensor(mode):
    """
    Feature: Add operation with empty tensors
    Description: Test mint.add handling of empty tensor inputs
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

    expect_grad = test_module.grad_pytorch_impl(pt_x, pt_y)
    ms_grad = test_module.grad_mindspore_impl(ms_x, ms_y)
    for expect_g, ms_g in zip(expect_grad, ms_grad):
        allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_add_ext_broadcast(mode):
    """
    Feature: Add operation with broadcasting
    Description: Test mint.add handling of tensor broadcasting during addition
    Expectation: Broadcasting behavior should match PyTorch results, including backward gradients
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
def test_add_ext_nan_inf(mode):
    """
    Feature: Add operation with NaN and Inf values
    Description: Test mint.add handling of tensors containing NaN and Inf values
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
def test_add_ext_multi_dim(mode, shape):
    """
    Feature: Add operation with multi-dimensional tensors
    Description: Test mint.add handling of tensors with different dimensions (1D to 8D)
    Expectation: Addition should work correctly for all tested dimensions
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
def test_add_ext_non_contiguous(mode):
    """
    Feature: Add operation with non-contiguous tensors
    Description: Test mint.add handling of non-contiguous (sliced) tensor inputs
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
def test_add_ext_all_dtypes(dtype):
    """
    Feature: Add operation with different data types
    Description: Test mint.add handling of various supported data types
    Expectation: Addition should work correctly for all tested data types
    """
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
def test_add_ext_dynamic_shape():
    """
    Feature: Add operation with dynamic shapes
    Description: Test mint.add handling of dynamic shape tensors
    Expectation: Should correctly compute results with dynamic input shapes
    """
    ms.context.set_context(mode=ms.GRAPH_MODE)
    x_dyn = ms.Tensor(shape=[None, 3], dtype=ms.float32)
    y_dyn = ms.Tensor(shape=[None, 3], dtype=ms.float32)
    net = MSNet()
    net.set_inputs(x_dyn, y_dyn)

    x = generate_random_input((2, 3), np.float32)
    y = generate_random_input((2, 3), np.float32)
    out1 = net(ms.tensor(x), ms.tensor(y))
    assert out1.shape == (2, 3)

    x2 = generate_random_input((5, 3), np.float32)
    y2 = generate_random_input((5, 3), np.float32)
    out2 = net(ms.tensor(x2), ms.tensor(y2))
    assert out2.shape == (5, 3)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_add_ext_value_range():
    """
    Feature: Add operation with extreme values
    Description: Test mint.add handling of tensors with extreme value ranges
    Expectation: Should correctly handle extreme values without unexpected overflow behavior
    """
    x = np.array([np.finfo(np.float32).max, -np.finfo(np.float32).max], dtype=np.float32)
    y = np.array([1.0, -1.0], dtype=np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    expect_grad = test_module.grad_pytorch_impl(pt_x, pt_y)
    ms_grad = test_module.grad_mindspore_impl(ms_x, ms_y)
    for expect_g, ms_g in zip(expect_grad, ms_grad):
        allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_add_ext_functional():
    """
    Feature: Functional API for add operation
    Description: Test the functional interface of add operation
    Expectation: Functional API should produce correct results with expected shape
    """
    x = generate_random_input((2, 2), np.float32)
    y = generate_random_input((2, 2), np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    out = ops.add(ms_x, ms_y)
    assert out.shape == (2, 2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('batch', [8, 16, 32, 64, 128])
def test_add_ext_vmap(batch):
    """
    Feature: Add operation with vmap support
    Description: Test mint.add compatibility with vmap for batch processing
    Expectation: vmap should correctly apply add operation across batch dimensions
    """
    x = generate_random_input((batch, 3), np.float32)
    y = generate_random_input((batch, 3), np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)

    def add_func(a, b):
        """Helper function."""
        return mint.add(a, b)

    out = vmap(add_func)(ms_x, ms_y)
    assert out.shape == (batch, 3)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_add_ext_multi_dtype_mix():
    """
    Feature: Add operation with mixed data types
    Description: Test mint.add handling of tensors with different data types
    Expectation: Should correctly handle type promotion according to framework rules
    """
    x = generate_random_input((2,), np.float32)
    y = generate_random_input((2,), np.complex64)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    out = mint.add(ms_x, ms_y)
    assert out.dtype == ms.complex64


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.int32])
def test_add_scalar_basic(mode, dtype):
    """
    Feature: Basic functionality of tensor-scalar addition
    Description: Test basic forward and backward functionality of mint.add for tensor-scalar addition
    Expectation: Results from MindSpore should match PyTorch results
    """
    x = generate_random_input((2, 3), dtype)
    scalar = 3
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x, scalar)

    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(ms_x, scalar)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x, scalar)
        ms_grad = test_module.grad_mindspore_impl(ms_x, scalar)
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_add_scalar_empty_tensor(mode):
    """
    Feature: Scalar addition with empty tensors
    Description: Test mint.add handling of empty tensor and scalar addition
    Expectation: Results should match PyTorch for empty tensor and scalar addition
    """
    x = np.array([], dtype=np.float32)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    scalar = 5
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x, scalar)

    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(ms_x, scalar)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    expect_grad = test_module.grad_pytorch_impl(pt_x, scalar)
    ms_grad = test_module.grad_mindspore_impl(ms_x, scalar)
    allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)


@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.complex64, np.complex128, np.bool_
])
def test_add_scalar_all_dtypes(dtype):
    """
    Feature: Scalar addition with different data types
    Description: Test mint.add handling of scalar addition for various data types
    Expectation: Addition should work correctly for all supported data types
    """
    if dtype in (np.complex64, np.complex128):
        pytest.xfail("MindSpore add_scalar does not support complex scalars on CPU.")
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
def test_add_scalar_value_range():
    """
    Feature: Scalar addition with extreme values
    Description: Test mint.add handling of extreme scalar values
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
def test_add_scalar_functional():
    """
    Feature: Functional API for scalar addition
    Description: Test the functional interface of scalar addition
    Expectation: Functional API should produce correct results with expected shape
    """
    x = generate_random_input((2, 2), np.float32)
    ms_x = ms.tensor(x)
    out = ops.add(ms_x, 3.0)
    assert out.shape == (2, 2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('batch', [8, 16, 32, 64, 128])
def test_add_scalar_vmap(batch):
    """
    Feature: Scalar addition with vmap support
    Description: Test mint.add compatibility with vmap for batch scalar addition
    Expectation: vmap should correctly apply scalar addition across batch dimensions
    """
    x = generate_random_input((batch, 3), np.float32)
    ms_x = ms.tensor(x)

    def add_func(a):
        """Helper function."""
        return mint.add(a, 2.0)

    out = vmap(add_func)(ms_x)
    assert out.shape == (batch, 3)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
def test_add_scalar_dynamic_shape():
    """
    Feature: Scalar addition with dynamic shapes
    Description: Test mint.add handling of dynamic shapes with scalar inputs
    Expectation: Should correctly support dynamic shapes in GRAPH_MODE when scalar is constant
    """
    ms.context.set_context(mode=ms.GRAPH_MODE)

    class ScalarAddNet(Cell):
        """Network for tensor + scalar with dynamic shape"""
        def construct(self, *inputs, **_kwargs):
            """Helper function."""
            x = inputs[0]
            return mint.add(x, 2.0)

    net = ScalarAddNet()

    x_dyn = ms.Tensor(shape=[None, 3], dtype=ms.float32)
    net.set_inputs(x_dyn)

    x1 = generate_random_input((2, 3), np.float32)
    out1 = net(ms.tensor(x1))
    assert out1.shape == (2, 3)
    np.testing.assert_allclose(out1.asnumpy(), x1 + 2.0)

    x2 = generate_random_input((5, 3), np.float32)
    out2 = net(ms.tensor(x2))
    assert out2.shape == (5, 3)
    np.testing.assert_allclose(out2.asnumpy(), x2 + 2.0)

    x3 = generate_random_input((1, 3), np.float32)
    out3 = net(ms.tensor(x3))
    assert out3.shape == (1, 3)
    np.testing.assert_allclose(out3.asnumpy(), x3 + 2.0)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('dtype1, dtype2', [
    (np.float32, np.int32),
    (np.float16, np.float64),
    (np.bool_, np.float32),
    (np.complex64, np.float32),
    (np.float64, np.complex128),
])
def test_add_ext_implicit_cast(dtype1, dtype2):
    """
    Feature: Implicit type casting in add operation
    Description: Test mint.add handling of implicit type casting between different dtypes
    Expectation: Type casting behavior and results should match PyTorch results
    """
    # Generate random test inputs
    x = generate_random_input((2, 2), dtype1)
    y = generate_random_input((2, 2), dtype2)

    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = TestModule()
    ms_out = test_module.forward_mindspore_impl(ms_x, ms_y)
    pt_out = torch.add(pt_x, pt_y)

    ms_dtype = str(ms_out.dtype).lower().replace("ms.", "").replace("torch.", "")
    pt_dtype = str(pt_out.dtype).lower().replace("ms.", "").replace("torch.", "")
    assert ms_dtype == pt_dtype, f"dtype mismatch: MindSpore={ms_dtype}, PyTorch={pt_dtype}"
    allclose_nparray(ms_out.asnumpy(), pt_out.detach().numpy(), equal_nan=True)

    if needs_backward(dtype1) and needs_backward(dtype2):
        expect_grad = test_module.grad_pytorch_impl(pt_x.clone(), pt_y.clone())
        ms_grad = test_module.grad_mindspore_impl(ms_x, ms_y)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)
