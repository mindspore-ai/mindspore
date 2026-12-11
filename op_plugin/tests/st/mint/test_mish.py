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
""" mish op test case """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore.nn import Cell
from mindspore import mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward
from tests.utils.grad import GradOfFirstInput
import torch
import torch.nn.functional as F


def generate_random_input(shape, dtype):
    """
    Generate random input data for testing

    Args:
        shape (tuple): Shape of the tensor to generate
        dtype: Data type of the tensor

    Returns:
        numpy.ndarray: Random tensor with specified shape and dtype
    """
    if dtype in [np.complex64, np.complex128]:
        real = np.random.uniform(-1, 1, shape).astype(np.float32)
        imag = np.random.uniform(-1, 1, shape).astype(np.float32)
        return (real + 1j * imag).astype(dtype)
    return np.random.uniform(-1, 1, shape).astype(dtype)


class MSNet(Cell):
    """MindSpore network for mish operation"""

    def construct(self, x):
        """
        Construct method for mish operation

        Args:
            x: Input tensor

        Returns:
            Tensor: Mish activated tensor
        """
        out = mint.nn.functional.mish(x)
        return out


class CompareModule():
    """Test module for comparing PyTorch and MindSpore implementations"""

    def __init__(self):
        """Initialize the test module"""
        self.pt_forward_out = None
        self.grad_output_np = None

    def forward_pytorch_impl(self, pt_tensor):
        """PyTorch forward implementation"""
        self.pt_forward_out = F.mish(pt_tensor)
        return self.pt_forward_out

    def grad_pytorch_impl(self, pt_tensor):
        """PyTorch gradient implementation"""
        pt_tensor.requires_grad = True
        out = F.mish(pt_tensor)

        tmp = np.random.randn(*list(self.pt_forward_out.shape))
        self.grad_output_np = np.array(tmp, self.pt_forward_out.detach().numpy().dtype)
        grad_output_pt = torch.tensor(self.grad_output_np)

        out.backward(grad_output_pt)
        return pt_tensor.grad

    def forward_mindspore_impl(self, ms_tensor):
        """MindSpore forward implementation"""
        net = MSNet()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        out = net(ms_tensor)
        return out

    def grad_mindspore_impl(self, ms_tensor):
        """MindSpore gradient implementation"""
        net = MSNet()
        grad_output_ms = ms.tensor(self.grad_output_np)
        grad_net = GradOfFirstInput(net)
        grad_net.set_train()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")
        grad = grad_net(ms_tensor, grad_output_ms)
        return grad


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mish_standard(mode):
    """
    Feature: Standard forward and backward functionality test
    Description: Test basic functionality of mint.nn.functional.mish function
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    test_module = CompareModule()

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_module.forward_pytorch_impl(pt_tensor)
    ms_output = test_module.forward_mindspore_impl(ms_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensor)
        ms_grad = test_module.grad_mindspore_impl(ms_tensor)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mish_0d_to_8d(mode):
    """
    Feature: 0D-8D tensor test
    Description: Test mint.nn.functional.mish handling of 0D to 8D tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    shapes = [
        (),
        (3,),
        (2, 3),
        (2, 3, 4),
        (2, 3, 4, 5),
        (2, 2, 2, 2, 2),
        (2, 2, 2, 2, 2, 2),
        (2, 2, 2, 2, 2, 2, 2),
        (2, 2, 2, 2, 2, 2, 2, 2)
    ]

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    for shape in shapes:
        x = generate_random_input(shape, dtype)
        ms_tensor = ms.tensor(x)
        pt_tensor = torch.tensor(x)
        test_module = CompareModule()

        expect = test_module.forward_pytorch_impl(pt_tensor)
        ms_output = test_module.forward_mindspore_impl(ms_tensor)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

        if needs_backward(dtype):
            expect_grad = test_module.grad_pytorch_impl(pt_tensor)
            ms_grad = test_module.grad_mindspore_impl(ms_tensor)
            allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32])
def test_mish_all_dtypes(mode, dtype):
    """
    Feature: All data types test
    Description: Test mint.nn.functional.mish handling of various data types
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3, 4), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    test_module = CompareModule()

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_module.forward_pytorch_impl(pt_tensor)
    ms_output = test_module.forward_mindspore_impl(ms_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensor)
        ms_grad = test_module.grad_mindspore_impl(ms_tensor)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mish_empty_tensor(mode):
    """
    Feature: Empty tensor test
    Description: Test mint.nn.functional.mish handling of empty tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((0, 3, 4), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    test_module = CompareModule()

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_module.forward_pytorch_impl(pt_tensor)
    ms_output = test_module.forward_mindspore_impl(ms_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensor)
        ms_grad = test_module.grad_mindspore_impl(ms_tensor)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mish_nan_inf(mode):
    """
    Feature: NaN and Inf values test
    Description: Test mint.nn.functional.mish handling of NaN and Inf values
    Expectation: Expect correct results
    """
    x = np.array([[1.0, np.nan], [np.inf, -np.inf]], dtype=np.float32)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    test_module = CompareModule()

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_module.forward_pytorch_impl(pt_tensor)
    ms_output = test_module.forward_mindspore_impl(ms_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(np.float32):
        expect_grad = test_module.grad_pytorch_impl(pt_tensor)
        ms_grad = test_module.grad_mindspore_impl(ms_tensor)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mish_non_contiguous(mode):
    """
    Feature: Non-contiguous tensor test
    Description: Test mint.nn.functional.mish handling of non-contiguous tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((3, 4, 5), dtype)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_tensor = mint.transpose(ms.tensor(x), 0, 1)
    pt_tensor = torch.transpose(torch.tensor(x), 0, 1)

    assert not pt_tensor.is_contiguous()
    assert not ms_tensor.is_contiguous()
    test_module = CompareModule()
    expect = test_module.forward_pytorch_impl(pt_tensor)
    ms_output = test_module.forward_mindspore_impl(ms_tensor)
    # Add 1e-7 tolerance to handle 1-ULP diff between ATen SIMD (contiguous) and Scalar (non-contiguous) paths
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     rtol=1e-7, atol=1e-7, equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensor)
        ms_grad = test_module.grad_mindspore_impl(ms_tensor)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(),
                         rtol=1e-7, atol=1e-7, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_mish_input_range_validation(mode):
    """
    Feature: Input range validation test
    Description: Test mint.nn.functional.mish with extremely large and small values
    Expectation: Expect correct results
    """
    x_large = np.array([[1e30, -1e30], [1e15, -1e15]], dtype=np.float32)
    ms_tensor_large = ms.tensor(x_large)
    pt_tensor_large = torch.tensor(x_large)

    x_small = np.array([[1e-30, -1e-30], [1e-15, -1e-15]], dtype=np.float32)
    ms_tensor_small = ms.tensor(x_small)
    pt_tensor_small = torch.tensor(x_small)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    test_module_large = CompareModule()
    expect_large = test_module_large.forward_pytorch_impl(pt_tensor_large)
    ms_output_large = test_module_large.forward_mindspore_impl(ms_tensor_large)
    allclose_nparray(expect_large.detach().numpy(), ms_output_large.asnumpy(), equal_nan=True)

    if needs_backward(np.float32):
        expect_grad_large = test_module_large.grad_pytorch_impl(pt_tensor_large)
        ms_grad_large = test_module_large.grad_mindspore_impl(ms_tensor_large)
        allclose_nparray(expect_grad_large.detach().numpy(), ms_grad_large.asnumpy(), equal_nan=True)

    test_module_small = CompareModule()
    expect_small = test_module_small.forward_pytorch_impl(pt_tensor_small)
    ms_output_small = test_module_small.forward_mindspore_impl(ms_tensor_small)
    allclose_nparray(expect_small.detach().numpy(), ms_output_small.asnumpy(), equal_nan=True)

    if needs_backward(np.float32):
        expect_grad_small = test_module_small.grad_pytorch_impl(pt_tensor_small)
        ms_grad_small = test_module_small.grad_mindspore_impl(ms_tensor_small)
        allclose_nparray(expect_grad_small.detach().numpy(), ms_grad_small.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_mish_vmap_support(mode, batch_size):
    """
    Feature: Vmap support test
    Description: Test mint.nn.functional.mish support for vmap
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((batch_size, 2, 3), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    class VmapNet(Cell):
        def construct(self, x):
            return ms.vmap(mint.nn.functional.mish)(x)

    net = VmapNet()
    if ms.get_context('mode') == ms.GRAPH_MODE:
        net = jit(net, backend="ms_backend", jit_level="O0")
    ms_output = net(ms_tensor)

    expect = F.mish(pt_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        pt_tensor.requires_grad = True
        pt_out = F.mish(pt_tensor)
        pt_grad_out = torch.randn_like(pt_out)
        pt_out.backward(pt_grad_out)
        expect_grad = pt_tensor.grad

        ms_grad_net = GradOfFirstInput(VmapNet())
        ms_grad_net.set_train()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            ms_grad_net = jit(ms_grad_net, backend="ms_backend", jit_level="O0")
        ms_grad = ms_grad_net(ms_tensor, ms.tensor(pt_grad_out.numpy()))
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)
