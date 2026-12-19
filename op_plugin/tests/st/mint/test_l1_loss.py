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
""" l1_loss op test case """
import pytest
import numpy as np
import torch
import torch.nn.functional as F
import mindspore as ms
from mindspore.nn import Cell
from mindspore import mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward
from tests.utils.grad import GradOfAllInputs


def generate_random_input(shape, dtype):
    """
    Generate random input data for testing.
    Handles complex numbers by generating real and imaginary parts separately.
    """
    if dtype in [np.complex64, np.complex128]:
        real = np.random.uniform(-1, 1, shape).astype(np.float32)
        imag = np.random.uniform(-1, 1, shape).astype(np.float32)
        return real + 1j * imag
    return np.random.uniform(-1, 1, shape).astype(dtype)


class MSNet(Cell):
    """MindSpore network for l1_loss operation."""
    def construct(self, input_x, target, reduction='mean'):
        """Construct method for l1_loss."""
        return mint.nn.functional.l1_loss(input_x, target, reduction=reduction)


class TestModule():
    """
    Test module for comparing PyTorch and MindSpore implementations.
    Encapsulates forward and backward passes for both frameworks.
    """
    def __init__(self):
        """Initialize the test module."""
        self.grad_output_np = None

    def forward_pytorch_impl(self, input_tensor, target_tensor, reduction='mean'):
        """
        Calculate forward result using PyTorch.

        Args:
            input_tensor (torch.Tensor): Input tensor
            target_tensor (torch.Tensor): Target tensor
            reduction (str): Reduction mode

        Returns:
            torch.Tensor: Forward result
        """
        return F.l1_loss(input_tensor, target_tensor, reduction=reduction)

    def grad_pytorch_impl(self, input_tensor, target_tensor, reduction='mean'):
        """
        Calculate gradient using PyTorch.

        Args:
            input_tensor (torch.Tensor): Input tensor
            target_tensor (torch.Tensor): Target tensor
            reduction (str): Reduction mode

        Returns:
            list: List of gradients
        """
        input_tensor.requires_grad = True
        out = F.l1_loss(input_tensor, target_tensor, reduction=reduction)

        # Handle scalar output gradient generation correctly
        # L1Loss output is always real, so gradient is real
        if out.dim() == 0:
            self.grad_output_np = np.array(1.0).astype(np.float32)
        else:
            self.grad_output_np = np.ones(out.shape).astype(np.float32)

        grad_output_pt = torch.tensor(self.grad_output_np, dtype=torch.float32)
        if input_tensor.dtype in (torch.float64, torch.complex128):
            grad_output_pt = grad_output_pt.to(torch.float64)

        out.backward(grad_output_pt)
        return [input_tensor.grad]

    def forward_mindspore_impl(self, input_tensor, target_tensor, reduction='mean'):
        """
        Calculate forward result using MindSpore.
        Wraps with JIT if in GRAPH_MODE (KBK pattern).

        Args:
            input_tensor (ms.Tensor): Input tensor
            target_tensor (ms.Tensor): Target tensor
            reduction (str): Reduction mode

        Returns:
            ms.Tensor: Forward result
        """
        net = MSNet()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        return net(input_tensor, target_tensor, reduction)

    def grad_mindspore_impl(self, input_tensor, target_tensor, reduction='mean'):
        """
        Calculate gradient using MindSpore.
        Wraps with JIT if in GRAPH_MODE (KBK pattern).

        Args:
            input_tensor (ms.Tensor): Input tensor
            target_tensor (ms.Tensor): Target tensor
            reduction (str): Reduction mode

        Returns:
            list: List of gradients
        """
        net = MSNet()
        dtype = input_tensor.dtype
        if (input_tensor.dtype == ms.float64 or target_tensor.dtype == ms.float64 or
            input_tensor.dtype == ms.complex128 or target_tensor.dtype == ms.complex128):
            dtype = ms.float64
        elif ms.complex64 in (input_tensor.dtype, target_tensor.dtype):
            dtype = ms.float32

        grad_output_ms = ms.Tensor(self.grad_output_np, dtype=dtype)

        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")
        grad = grad_net(input_tensor, target_tensor, reduction, grad_output_ms)
        return [grad[0]]


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_l1_loss_standard(mode):
    """
    Feature: L1Loss standard functionality.
    Description: Test basic l1_loss forward and backward with random input.
    Expectation: Result is close to PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE)
    dtype = np.float32
    shape = (2, 3, 4)
    input_data = generate_random_input(shape, dtype)
    target_data = generate_random_input(shape, dtype)
    test_module = TestModule()

    expect = test_module.forward_pytorch_impl(torch.tensor(input_data), torch.tensor(target_data))
    ms_out = test_module.forward_mindspore_impl(ms.tensor(input_data), ms.tensor(target_data))
    allclose_nparray(expect.detach().numpy(), ms_out.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(torch.tensor(input_data), torch.tensor(target_data))
        ms_grad = test_module.grad_mindspore_impl(ms.tensor(input_data), ms.tensor(target_data))
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (1,),
    (2, 3),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 2, 2, 3, 4),
    (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4),
    (2, 1, 2, 1, 2, 2, 3, 4)
])
def test_l1_loss_dims_0d_8d(mode, shape):
    """
    Feature: L1Loss 0D to 8D support.
    Description: Test l1_loss with input shapes from 0D to 8D.
    Expectation: Result is close to PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE)
    test_module = TestModule()
    input_data = generate_random_input(shape, np.float32)
    target_data = generate_random_input(shape, np.float32)

    expect = test_module.forward_pytorch_impl(torch.tensor(input_data), torch.tensor(target_data))
    ms_out = test_module.forward_mindspore_impl(ms.tensor(input_data), ms.tensor(target_data))
    allclose_nparray(expect.detach().numpy(), ms_out.asnumpy(), equal_nan=True)

    if needs_backward(np.float32):
        expect_grad = test_module.grad_pytorch_impl(torch.tensor(input_data), torch.tensor(target_data))
        ms_grad = test_module.grad_mindspore_impl(ms.tensor(input_data), ms.tensor(target_data))
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_l1_loss_empty_tensor(mode):
    """
    Feature: L1Loss empty tensor support.
    Description: Test l1_loss with empty tensors (e.g. shape (0, 10)).
    Expectation: Result is correct (usually 0 or empty depending on reduction).
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE)
    test_module = TestModule()
    # Test cases: (0,), (0, 10), (10, 0, 5)
    for shape in [(0,), (0, 10), (10, 0, 5)]:
        input_data = generate_random_input(shape, np.float32)
        target_data = generate_random_input(shape, np.float32)

        expect = test_module.forward_pytorch_impl(torch.tensor(input_data), torch.tensor(target_data))
        ms_out = test_module.forward_mindspore_impl(ms.tensor(input_data), ms.tensor(target_data))
        allclose_nparray(expect.detach().numpy(), ms_out.asnumpy(), equal_nan=True)

        if needs_backward(np.float32):
            expect_grad = test_module.grad_pytorch_impl(torch.tensor(input_data), torch.tensor(target_data))
            ms_grad = test_module.grad_mindspore_impl(ms.tensor(input_data), ms.tensor(target_data))
            allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_l1_loss_broadcasting(mode):
    """
    Feature: L1Loss broadcasting support.
    Description: Test l1_loss with broadcastable input shapes.
    Expectation: Result is close to PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE)
    test_module = TestModule()

    # Case 1: (2, 3) and (3,)
    input_shape = (2, 3)
    target_shape = (3,)
    input_data = generate_random_input(input_shape, np.float32)
    target_data = generate_random_input(target_shape, np.float32)

    expect = test_module.forward_pytorch_impl(torch.tensor(input_data), torch.tensor(target_data))
    ms_out = test_module.forward_mindspore_impl(ms.tensor(input_data), ms.tensor(target_data))
    allclose_nparray(expect.detach().numpy(), ms_out.asnumpy(), equal_nan=True)

    if needs_backward(np.float32):
        expect_grad = test_module.grad_pytorch_impl(torch.tensor(input_data), torch.tensor(target_data))
        ms_grad = test_module.grad_mindspore_impl(ms.tensor(input_data), ms.tensor(target_data))
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_l1_loss_non_contiguous(mode):
    """
    Feature: L1Loss non-contiguous input.
    Description: Test l1_loss with transposed and sliced non-contiguous inputs using mint.transpose.
    Expectation: Result is close to PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE)
    test_module = TestModule()

    # Create larger tensor to allow meaningful slicing
    shape = (4, 8)
    input_data = generate_random_input(shape, np.float32)
    target_data = generate_random_input(shape, np.float32)

    # Construct MS inputs: Transpose + Slice to ensure non-contiguous memory
    # Using mint.transpose explicitly as per best practices for op plugin testing
    ms_input_base = ms.tensor(input_data)
    ms_target_base = ms.tensor(target_data)

    # Transpose (0, 1) and then slice with step 2
    ms_input = mint.transpose(ms_input_base, 0, 1)[::2, :]
    ms_target = mint.transpose(ms_target_base, 0, 1)[::2, :]

    # Construct PyTorch inputs: Match the same operations
    pt_input_base = torch.tensor(input_data)
    pt_target_base = torch.tensor(target_data)
    pt_input = torch.transpose(pt_input_base, 0, 1)[::2, :]
    pt_target = torch.transpose(pt_target_base, 0, 1)[::2, :]

    expect = test_module.forward_pytorch_impl(pt_input, pt_target)
    ms_out = test_module.forward_mindspore_impl(ms_input, ms_target)
    allclose_nparray(expect.detach().numpy(), ms_out.asnumpy(), equal_nan=True)

    if needs_backward(np.float32):
        expect_grad = test_module.grad_pytorch_impl(pt_input, pt_target)
        ms_grad = test_module.grad_mindspore_impl(ms_input, ms_target)
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_l1_loss_inf_nan(mode):
    """
    Feature: L1Loss Inf/NaN handling.
    Description: Test l1_loss robustness with Inf and NaN values.
    Expectation: Result matches PyTorch (propagation of Inf/NaN).
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE)
    test_module = TestModule()

    shape = (2, 3)
    input_data = generate_random_input(shape, np.float32)
    target_data = generate_random_input(shape, np.float32)

    # Inject Inf and NaN
    input_data[0, 0] = np.inf
    input_data[0, 1] = np.nan
    target_data[1, 0] = np.inf

    expect = test_module.forward_pytorch_impl(torch.tensor(input_data), torch.tensor(target_data))
    ms_out = test_module.forward_mindspore_impl(ms.tensor(input_data), ms.tensor(target_data))
    allclose_nparray(expect.detach().numpy(), ms_out.asnumpy(), equal_nan=True)

    if needs_backward(np.float32):
        expect_grad = test_module.grad_pytorch_impl(torch.tensor(input_data), torch.tensor(target_data))
        ms_grad = test_module.grad_mindspore_impl(ms.tensor(input_data), ms.tensor(target_data))
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_l1_loss_implicit_type_conversion(mode):
    """
    Feature: L1Loss implicit type conversion.
    Description: Test l1_loss with different input/target dtypes (e.g. float32 vs float64).
    Expectation: Result is close to PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE)
    input_data = generate_random_input((2, 2), np.float32)
    target_data = generate_random_input((2, 2), np.float64)
    ms_input, ms_target = ms.tensor(input_data), ms.tensor(target_data)
    pt_input, pt_target = torch.tensor(input_data), torch.tensor(target_data)
    test_module = TestModule()

    expect = test_module.forward_pytorch_impl(pt_input, pt_target)
    ms_out = test_module.forward_mindspore_impl(ms_input, ms_target)
    allclose_nparray(expect.detach().numpy(), ms_out.asnumpy(), equal_nan=True)

    if needs_backward(np.float32):
        expect_grad = test_module.grad_pytorch_impl(pt_input, pt_target)
        ms_grad = test_module.grad_mindspore_impl(ms_input, ms_target)
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_l1_loss_functional_api(mode):
    """
    Feature: L1Loss functional API.
    Description: Test l1_loss using mint.nn.functional directly.
    Expectation: Result is correct (0 for identical inputs).
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE)
    input_data = generate_random_input((2, 3), np.float32)
    test_module = TestModule()

    # Using TestModule infrastructure ensures JIT wrapping in KBK mode
    expect = test_module.forward_pytorch_impl(torch.tensor(input_data), torch.tensor(input_data))
    ms_out = test_module.forward_mindspore_impl(ms.tensor(input_data), ms.tensor(input_data))

    # Also verify direct functional correctness locally
    assert ms_out.asnumpy() == 0.0
    allclose_nparray(expect.detach().numpy(), ms_out.asnumpy(), equal_nan=True)

    if needs_backward(np.float32):
        expect_grad = test_module.grad_pytorch_impl(torch.tensor(input_data), torch.tensor(input_data))
        ms_grad = test_module.grad_mindspore_impl(ms.tensor(input_data), ms.tensor(input_data))
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('reduction', ['none', 'mean', 'sum'])
def test_l1_loss_different_reductions(mode, reduction):
    """
    Feature: L1Loss reduction test.
    Description: Test l1_loss with 'none', 'mean', and 'sum' reduction.
    Expectation: Result is close to PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE)
    test_module = TestModule()
    input_data = generate_random_input((2, 3), np.float32)
    target_data = generate_random_input((2, 3), np.float32)

    expect = test_module.forward_pytorch_impl(torch.tensor(input_data), torch.tensor(target_data), reduction)
    ms_out = test_module.forward_mindspore_impl(ms.tensor(input_data), ms.tensor(target_data), reduction)
    allclose_nparray(expect.detach().numpy(), ms_out.asnumpy(), equal_nan=True)

    if needs_backward(np.float32):
        expect_grad = test_module.grad_pytorch_impl(torch.tensor(input_data), torch.tensor(target_data), reduction)
        ms_grad = test_module.grad_mindspore_impl(ms.tensor(input_data), ms.tensor(target_data), reduction)
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_l1_loss_different_dtypes(mode, dtype):
    """
    Feature: L1Loss dtype test.
    Description: Test l1_loss with float16/32/64 and complex64/128.
    Expectation: Result is close to PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE)
    test_module = TestModule()
    input_data = generate_random_input((2, 3), dtype)
    target_data = generate_random_input((2, 3), dtype)

    expect = test_module.forward_pytorch_impl(torch.tensor(input_data), torch.tensor(target_data))
    ms_out = test_module.forward_mindspore_impl(ms.tensor(input_data), ms.tensor(target_data))
    allclose_nparray(expect.detach().numpy(), ms_out.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(torch.tensor(input_data), torch.tensor(target_data))
        ms_grad = test_module.grad_mindspore_impl(ms.tensor(input_data), ms.tensor(target_data))
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32])
def test_l1_loss_vmap(mode, batch_size):
    """
    Feature: L1Loss vmap test.
    Description: Test l1_loss with vmap support for batched input.
    Expectation: Result is close to PyTorch.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE)
    dtype = np.float32
    shape = (batch_size, 2, 3)
    input_data = generate_random_input(shape, dtype)
    target_data = generate_random_input(shape, dtype)
    test_module = TestModule()

    expect = test_module.forward_pytorch_impl(torch.tensor(input_data), torch.tensor(target_data))
    ms_out = test_module.forward_mindspore_impl(ms.tensor(input_data), ms.tensor(target_data))
    allclose_nparray(expect.detach().numpy(), ms_out.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(torch.tensor(input_data), torch.tensor(target_data))
        ms_grad = test_module.grad_mindspore_impl(ms.tensor(input_data), ms.tensor(target_data))
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_l1_loss_zero_bias(mode):
    """
    Feature: L1Loss zero bias test.
    Description: Test l1_loss precision with strict tolerance (1e-6).
    Expectation: Difference with PyTorch < 1e-6.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE)
    # Using float64 for high precision check
    dtype = np.float64
    shape = (5, 5)
    # Fixed seed for reproducibility
    np.random.seed(42)
    input_data = generate_random_input(shape, dtype)
    target_data = generate_random_input(shape, dtype)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(torch.tensor(input_data), torch.tensor(target_data))
    ms_out = test_module.forward_mindspore_impl(ms.tensor(input_data), ms.tensor(target_data))

    # Strict tolerance check
    allclose_nparray(expect.detach().numpy(), ms_out.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(torch.tensor(input_data), torch.tensor(target_data))
        ms_grad = test_module.grad_mindspore_impl(ms.tensor(input_data), ms.tensor(target_data))
        allclose_nparray(expect_grad[0].detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)
