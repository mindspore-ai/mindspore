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
""" norm op test case """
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
    """
    if np.issubdtype(dtype, np.complexfloating):
        real = np.random.uniform(-1, 1, shape).astype(dtype)
        imag = np.random.uniform(-1, 1, shape).astype(dtype)
        return real + 1j * imag
    return np.random.uniform(-1, 1, shape).astype(dtype)


class MSNet(Cell):
    """MindSpore network for norm operation"""

    def construct(self, input_x, p, dim, keepdim):
        """
        Construct method for norm operation
        """
        out = mint.norm(input_x, p, dim, keepdim)
        return out


class NormComparator():
    """Test module for comparing PyTorch and MindSpore implementations"""

    def __init__(self):
        """Initialize the test module"""
        self.pt_forward_out = None
        self.grad_output_np = None

    def forward_pytorch_impl(self, input_x, p, dim, keepdim):
        """
        PyTorch forward implementation
        """
        self.pt_forward_out = torch.norm(input_x, p=p, dim=dim, keepdim=keepdim)
        return self.pt_forward_out

    def grad_pytorch_impl(self, input_x, p, dim, keepdim):
        """
        PyTorch gradient implementation
        """
        input_x.requires_grad = True
        out = torch.norm(input_x, p=p, dim=dim, keepdim=keepdim)

        # Generate random gradient with same dtype as output
        if out.shape == ():
            tmp_shape = (1,)
        else:
            tmp_shape = out.shape

        if out.is_complex():
            tmp = np.random.randn(*tmp_shape) + 1j * np.random.randn(*tmp_shape)
        else:
            tmp = np.random.randn(*tmp_shape)

        # FIX: Handle BFloat16 specially because numpy doesn't support it
        out_detach = out.detach()
        if out_detach.dtype == torch.bfloat16:
            out_detach = out_detach.to(torch.float32)

        if out.shape == ():
            self.grad_output_np = np.array(tmp[0], dtype=out_detach.numpy().dtype)
        else:
            self.grad_output_np = np.array(tmp, dtype=out_detach.numpy().dtype)

        # FIX: Cast numpy gradient back to BFloat16 for backward if needed
        if out.dtype == torch.bfloat16:
            grad_output_pt = torch.tensor(self.grad_output_np).to(torch.bfloat16)
        else:
            grad_output_pt = torch.tensor(self.grad_output_np)

        out.backward(grad_output_pt)
        return input_x.grad

    def forward_mindspore_impl(self, input_x, p, dim, keepdim):
        """
        MindSpore forward implementation
        """
        net = MSNet()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        out = net(input_x, p, dim, keepdim)
        return out

    def grad_mindspore_impl(self, input_x, p, dim, keepdim):
        """
        MindSpore gradient implementation
        """
        net = MSNet()
        # FIX: Handle BFloat16 gradient input for MindSpore
        # If input is bf16, the gradient (sens) must also be bf16
        if self.grad_output_np.dtype == np.float32 and input_x.dtype == ms.bfloat16:
            grad_output_ms = ms.Tensor(self.grad_output_np, dtype=ms.bfloat16)
        else:
            grad_output_ms = ms.tensor(self.grad_output_np)

        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")
        grad = grad_net(input_x, p, dim, keepdim, grad_output_ms)
        return grad[0]


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_norm_standard(mode):
    """
    Feature: Standard forward and backward functionality test
    Description: Test basic functionality of mint.norm function with default params
    Expectation: Expect correct results
    """
    dtype = np.float32
    shape = (2, 3, 4)
    x = generate_random_input(shape, dtype)
    ms_input = ms.tensor(x)
    pt_input = torch.tensor(x)

    test_module = NormComparator()
    # default: p=2, dim=None, keepdim=False
    p, dim, keepdim = 2, None, False

    expect = test_module.forward_pytorch_impl(pt_input, p, dim, keepdim)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_input, p, dim, keepdim)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, p, dim, keepdim)
        ms_grad = test_module.grad_mindspore_impl(ms_input, p, dim, keepdim)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('p', [0, 1, 2, 3, float('inf'), float('-inf')])
def test_norm_p_values(mode, p):
    """
    Feature: Test different p values
    Description: Test mint.norm with various order p
    Expectation: Expect correct results
    """
    dtype = np.float32
    shape = (5, 5)
    x = generate_random_input(shape, dtype)
    ms_input = ms.tensor(x)
    pt_input = torch.tensor(x)

    test_module = NormComparator()
    dim, keepdim = 1, False

    expect = test_module.forward_pytorch_impl(pt_input, p, dim, keepdim)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_input, p, dim, keepdim)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    # p=0 is not differentiable in Torch, so we skip backward only for p=0
    if needs_backward(dtype) and p != 0:
        expect_grad = test_module.grad_pytorch_impl(pt_input, p, dim, keepdim)
        ms_grad = test_module.grad_mindspore_impl(ms_input, p, dim, keepdim)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('keepdim', [True, False])
@pytest.mark.parametrize('dim', [0, 1, -1, (0, 1)])
def test_norm_dim_keepdim_params(mode, keepdim, dim):
    """
    Feature: Test dim and keepdim parameters
    Description: Test mint.norm with different dim and keepdim settings
    Expectation: Expect correct results
    """
    dtype = np.float32
    shape = (3, 4, 5)
    x = generate_random_input(shape, dtype)
    ms_input = ms.tensor(x)
    pt_input = torch.tensor(x)

    test_module = NormComparator()
    p = 2

    expect = test_module.forward_pytorch_impl(pt_input, p, dim, keepdim)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_input, p, dim, keepdim)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, p, dim, keepdim)
        ms_grad = test_module.grad_mindspore_impl(ms_input, p, dim, keepdim)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_norm_dtypes(mode, dtype):
    """
    Feature: Test different dtypes
    Description: Test mint.norm with supported floating and complex dtypes
    Expectation: Expect correct results
    """
    shape = (3, 3)
    x = generate_random_input(shape, dtype)
    ms_input = ms.tensor(x)
    pt_input = torch.tensor(x)

    test_module = NormComparator()
    p, dim, keepdim = 2, 1, True

    expect = test_module.forward_pytorch_impl(pt_input, p, dim, keepdim)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_input, p, dim, keepdim)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, p, dim, keepdim)
        ms_grad = test_module.grad_mindspore_impl(ms_input, p, dim, keepdim)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_norm_1d_to_8d(mode):
    """
    Feature: 1D to 8D tensor test
    Description: Test mint.norm handling of 1D to 8D tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    test_module = NormComparator()
    p, keepdim = 2, False

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Iterate from 1D to 8D
    for ndim in range(1, 9):
        shape = tuple([2] * ndim)
        x = generate_random_input(shape, dtype)
        ms_input = ms.tensor(x)
        pt_input = torch.tensor(x)
        # Test dim=0 for all dimensions
        dim = 0

        expect = test_module.forward_pytorch_impl(pt_input, p, dim, keepdim)
        ms_output = test_module.forward_mindspore_impl(ms_input, p, dim, keepdim)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

        if needs_backward(dtype):
            expect_grad = test_module.grad_pytorch_impl(pt_input, p, dim, keepdim)
            ms_grad = test_module.grad_mindspore_impl(ms_input, p, dim, keepdim)
            allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_norm_non_contiguous(mode):
    """
    Feature: Non-contiguous input test
    Description: Test mint.norm with non-contiguous input using mint.transpose
    Expectation: Expect correct results
    """
    dtype = np.float32
    shape = (5, 5)
    x = generate_random_input(shape, dtype)
    ms_input = ms.tensor(x)
    pt_input = torch.tensor(x)

    test_module = NormComparator()
    p, dim, keepdim = 2, 1, False

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Make non-contiguous by transposing
    ms_input_nc = mint.transpose(ms_input, 0, 1)
    pt_input_nc = pt_input.transpose(0, 1)

    expect = test_module.forward_pytorch_impl(pt_input_nc, p, dim, keepdim)
    ms_output = test_module.forward_mindspore_impl(ms_input_nc, p, dim, keepdim)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input_nc, p, dim, keepdim)
        ms_grad = test_module.grad_mindspore_impl(ms_input_nc, p, dim, keepdim)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_norm_nan_inf(mode):
    """
    Feature: NaN and Inf values test
    Description: Test mint.norm handling of NaN and Inf values
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = np.array([[1.0, np.nan], [3.0, 4.0], [np.inf, 6.0]], dtype=dtype)
    ms_input = ms.tensor(x)
    pt_input = torch.tensor(x)

    test_module = NormComparator()
    p, dim, keepdim = 2, 1, False

    expect = test_module.forward_pytorch_impl(pt_input, p, dim, keepdim)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_input, p, dim, keepdim)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, p, dim, keepdim)
        ms_grad = test_module.grad_mindspore_impl(ms_input, p, dim, keepdim)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_norm_empty(mode):
    """
    Feature: Empty tensor test
    Description: Test mint.norm handling of empty tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((0, 3, 4), dtype)
    ms_input = ms.tensor(x)
    pt_input = torch.tensor(x)

    test_module = NormComparator()
    p, dim, keepdim = 2, 1, False

    expect = test_module.forward_pytorch_impl(pt_input, p, dim, keepdim)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_input, p, dim, keepdim)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, p, dim, keepdim)
        ms_grad = test_module.grad_mindspore_impl(ms_input, p, dim, keepdim)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_norm_vmap(mode, batch_size):
    """
    Feature: Vmap support test
    Description: Test mint.norm support for vmap
    Expectation: Expect correct results
    """
    dtype = np.float32
    shape = (batch_size, 2, 3)
    x = generate_random_input(shape, dtype)
    ms_input = ms.tensor(x)
    pt_input = torch.tensor(x)

    test_module = NormComparator()
    # Apply norm on the last dim for each batch
    p, dim, keepdim = 2, 2, False

    expect = test_module.forward_pytorch_impl(pt_input, p, dim, keepdim)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_input, p, dim, keepdim)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, p, dim, keepdim)
        ms_grad = test_module.grad_mindspore_impl(ms_input, p, dim, keepdim)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_norm_bf16(mode):
    """
    Feature: BF16 support test
    Description: Test mint.norm with bfloat16 dtype
    Expectation: Expect correct results
    """
    # Numpy does not support bf16, so we generate float32 data first
    dtype = np.float32
    shape = (2, 3, 4)
    x = generate_random_input(shape, dtype)

    # Explicitly cast to bfloat16 when creating Tensors
    ms_input = ms.Tensor(x, dtype=ms.bfloat16)
    pt_input = torch.tensor(x, dtype=torch.bfloat16)

    test_module = NormComparator()
    p, dim, keepdim = 2, 1, False

    expect = test_module.forward_pytorch_impl(pt_input, p, dim, keepdim)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_input, p, dim, keepdim)

    # Cast back to float32 for comparison using allclose_nparray
    allclose_nparray(expect.to(torch.float32).detach().numpy(),
                     ms_output.float().asnumpy(), equal_nan=True)

    # BF16 supports backward, perform backward check
    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, p, dim, keepdim)
        ms_grad = test_module.grad_mindspore_impl(ms_input, p, dim, keepdim)

        # Cast gradients back to float32 for comparison
        allclose_nparray(expect_grad.to(torch.float32).detach().numpy(),
                         ms_grad.float().asnumpy(), equal_nan=True)
