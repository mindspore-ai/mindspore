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
""" soft_margin_loss op test case """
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
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_target(shape, dtype):
    """
    Generate random target data for testing (usually 1 or -1)
    """
    return np.random.choice([-1.0, 1.0], size=shape).astype(dtype)


class MSNet(Cell):
    """MindSpore network for soft_margin_loss operation"""

    def construct(self, input_x, target, reduction='mean'):
        """
        Construct method for soft_margin_loss operation
        """
        out = mint.nn.functional.soft_margin_loss(input_x, target, reduction=reduction)
        return out


class TestModule():
    """Test module for comparing PyTorch and MindSpore implementations"""

    def __init__(self):
        """Initialize the test module"""
        self.pt_forward_out = None
        self.grad_output_np = None

    def forward_pytorch_impl(self, input_x, target, reduction='mean'):
        """
        PyTorch forward implementation
        """
        self.pt_forward_out = torch.nn.functional.soft_margin_loss(input_x, target, reduction=reduction)
        return self.pt_forward_out

    def grad_pytorch_impl(self, input_x, target, reduction='mean'):
        """
        PyTorch gradient implementation
        """
        input_x.requires_grad = True
        out = torch.nn.functional.soft_margin_loss(input_x, target, reduction=reduction)

        # Generate random gradient for output
        if self.grad_output_np is None:
            tmp = np.random.randn(*list(out.shape))
            self.grad_output_np = np.array(tmp, out.detach().numpy().dtype)

        grad_output_pt = torch.tensor(self.grad_output_np)

        out.backward(grad_output_pt)
        grads = [input_x.grad]
        return grads

    def forward_mindspore_impl(self, input_x, target, reduction='mean'):
        """
        MindSpore forward implementation
        """
        net = MSNet()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        out = net(input_x, target, reduction)
        return out

    def grad_mindspore_impl(self, input_x, target, reduction='mean'):
        """
        MindSpore gradient implementation
        """
        net = MSNet()
        if self.grad_output_np is None:
            raise ValueError("grad_output_np is not initialized. Run pytorch grad first.")

        grad_output_ms = ms.tensor(self.grad_output_np)

        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")

        grads = grad_net(input_x, target, reduction, grad_output_ms)
        # Return only input_x gradient
        return [grads[0]]


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_soft_margin_loss_standard(mode):
    """
    Feature: Standard forward and backward functionality test
    Description: Test basic functionality of mint.nn.functional.soft_margin_loss
    Expectation: Expect correct results
    """
    dtype = np.float32
    shape = (4, 5)
    x = generate_random_input(shape, dtype)
    y = generate_target(shape, dtype)

    ms_input = ms.tensor(x)
    ms_target = ms.tensor(y)
    pt_input = torch.tensor(x)
    pt_target = torch.tensor(y)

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
@pytest.mark.parametrize('reduction', ['mean', 'sum', 'none'])
def test_soft_margin_loss_different_reductions(mode, reduction):
    """
    Feature: Reduction mode test
    Description: Test soft_margin_loss with different reduction modes
    Expectation: Expect correct results
    """
    dtype = np.float32
    shape = (3, 4, 2)
    x = generate_random_input(shape, dtype)
    y = generate_target(shape, dtype)

    ms_input = ms.tensor(x)
    ms_target = ms.tensor(y)
    pt_input = torch.tensor(x)
    pt_target = torch.tensor(y)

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


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_soft_margin_loss_different_dtypes(mode, dtype):
    """
    Feature: Data type test
    Description: Test soft_margin_loss with different data types
    Expectation: Expect correct results
    """
    shape = (2, 3)
    x = generate_random_input(shape, dtype)
    y = generate_target(shape, dtype)

    ms_input = ms.tensor(x)
    ms_target = ms.tensor(y)
    pt_input = torch.tensor(x)
    pt_target = torch.tensor(y)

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


@pytest.mark.skip(reason="MindSpore primitive validation prohibits broadcasting for SoftMarginLoss")
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_soft_margin_loss_broadcasting(mode):
    """
    Feature: Broadcasting test
    Description: Test soft_margin_loss support for broadcasting
    Expectation: Expect correct results
    """
    dtype = np.float32
    # Input (3, 4), Target (3, 1) -> Broadcasts to (3, 4)
    x = generate_random_input((3, 4), dtype)
    y = generate_target((3, 1), dtype)

    ms_input = ms.tensor(x)
    ms_target = ms.tensor(y)
    pt_input = torch.tensor(x)
    pt_target = torch.tensor(y)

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
def test_soft_margin_loss_edge_cases_empty(mode):
    """
    Feature: Edge cases test (Empty Tensor)
    Description: Test soft_margin_loss with empty tensor
    Expectation: Expect correct results
    """
    dtype = np.float32
    # Empty tensor
    x = generate_random_input((0, 3), dtype)
    y = generate_target((0, 3), dtype)

    ms_input = ms.tensor(x)
    ms_target = ms.tensor(y)
    pt_input = torch.tensor(x)
    pt_target = torch.tensor(y)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_input, pt_target, 'none')

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_input, ms_target, 'none')
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, pt_target, 'none')
        ms_grad = test_module.grad_mindspore_impl(ms_input, ms_target, 'none')
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_soft_margin_loss_nan_inf(mode):
    """
    Feature: NaN and Inf values test
    Description: Test soft_margin_loss handling of NaN and Inf values
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = np.array([1.0, np.inf, -np.inf, np.nan], dtype=dtype)
    y = np.array([1.0, 1.0, 1.0, 1.0], dtype=dtype)

    ms_input = ms.tensor(x)
    ms_target = ms.tensor(y)
    pt_input = torch.tensor(x)
    pt_target = torch.tensor(y)

    test_module = TestModule()
    # Use 'none' reduction to check element-wise correctness
    expect = test_module.forward_pytorch_impl(pt_input, pt_target, 'none')

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_input, ms_target, 'none')
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_soft_margin_loss_zero_bias_with_torch(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.soft_margin_loss and torch_cpu computation
    Expectation: Expect complete consistency with torch_cpu results (High Precision)
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    y = generate_target((2, 3), dtype)

    ms_input = ms.tensor(x)
    ms_target = ms.tensor(y)
    pt_input = torch.tensor(x)
    pt_target = torch.tensor(y)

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
def test_soft_margin_loss_non_contiguous(mode):
    """
    Feature: Non-contiguous input test
    Description: Test soft_margin_loss with non-contiguous input using mint.transpose
    Expectation: Expect correct results
    """
    dtype = np.float32
    # Generate data (5, 4)
    x = generate_random_input((5, 4), dtype)
    y = generate_target((5, 4), dtype)

    ms_input_orig = ms.tensor(x)
    ms_target_orig = ms.tensor(y)

    # Make non-contiguous by transpose: (5, 4) -> (4, 5)
    # Note: mint.transpose creates a view/non-contiguous tensor
    ms_input = mint.transpose(ms_input_orig, 0, 1)
    ms_target = mint.transpose(ms_target_orig, 0, 1)

    # For PyTorch comparison, we transpose the numpy data and create new tensors
    # to ensure data content aligns with the transposed view
    x_transposed = x.transpose(1, 0)
    y_transposed = y.transpose(1, 0)
    pt_input = torch.tensor(x_transposed)
    pt_target = torch.tensor(y_transposed)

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
@pytest.mark.parametrize('ndims', range(9))
def test_soft_margin_loss_multidim(mode, ndims):
    """
    Feature: Multi-dimensional input test (0D to 8D)
    Description: Test soft_margin_loss with 0D to 8D tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    shape = tuple([2] * ndims) # (2, ..., 2)
    x = generate_random_input(shape, dtype)
    y = generate_target(shape, dtype)

    ms_input = ms.tensor(x)
    ms_target = ms.tensor(y)
    pt_input = torch.tensor(x)
    pt_target = torch.tensor(y)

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
def test_soft_margin_loss_vmap(mode):
    """
    Feature: Vmap support test
    Description: Test mint.soft_margin_loss support for vmap (Forward and Backward)
    Expectation: Expect correct results
    """
    dtype = np.float32
    batch_size = 4
    shape = (3, 3)
    x = generate_random_input((batch_size,) + shape, dtype)
    y = generate_target((batch_size,) + shape, dtype)

    ms_input = ms.tensor(x)
    ms_target = ms.tensor(y)

    # --- Vmap Forward ---
    def forward_fn(x, y):
        # reduction='none' preserves shape so vmap can stack them
        # However, even with 'mean', vmap should stack scalars to (N,)
        return mint.nn.functional.soft_margin_loss(x, y, reduction='none')

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    vmap_fwd = ms.vmap(forward_fn, in_axes=(0, 0))
    ms_output = vmap_fwd(ms_input, ms_target)

    # Validate Forward with Loop
    out_list = []
    for i in range(batch_size):
        res = forward_fn(ms_input[i], ms_target[i])
        out_list.append(res.asnumpy())

    expected = np.stack(out_list)
    allclose_nparray(expected, ms_output.asnumpy(), equal_nan=True)

    # --- Vmap Backward ---
    if needs_backward(dtype):
        def grad_fn(x, y):
            return ms.grad(forward_fn, 0)(x, y)

        vmap_bwd = ms.vmap(grad_fn, in_axes=(0, 0))
        ms_grad = vmap_bwd(ms_input, ms_target)

        # Validate Backward with Loop
        grad_list = []
        for i in range(batch_size):
            g = grad_fn(ms_input[i], ms_target[i])
            grad_list.append(g.asnumpy())

        expected_grad = np.stack(grad_list)
        allclose_nparray(expected_grad, ms_grad.asnumpy(), equal_nan=True)
