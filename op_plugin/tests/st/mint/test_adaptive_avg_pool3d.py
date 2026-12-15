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
""" adaptive_avg_pool3d op test case """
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
import torch.nn.functional as F_pt


def generate_random_input(shape, dtype):
    """
    Generate random input data for testing
    """
    return np.random.uniform(-1, 1, shape).astype(dtype)


class MSNet(Cell):
    """MindSpore network for adaptive_avg_pool3d operation"""

    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def construct(self, x):
        out = mint.nn.functional.adaptive_avg_pool3d(x, self.output_size)
        return out


class TestModule():
    """Test module for comparing PyTorch and MindSpore implementations"""

    def __init__(self, output_size):
        self.output_size = output_size

    def forward_pytorch_impl(self, pt_tensor):
        self.pt_forward_out = F_pt.adaptive_avg_pool3d(pt_tensor, self.output_size)
        return self.pt_forward_out

    def grad_pytorch_impl(self, pt_tensor):
        pt_tensor.requires_grad = True
        out = F_pt.adaptive_avg_pool3d(pt_tensor, self.output_size)

        tmp = np.random.randn(*list(self.pt_forward_out.shape))
        self.grad_output_np = np.array(tmp, self.pt_forward_out.detach().numpy().dtype)
        grad_output_pt = torch.tensor(self.grad_output_np)

        out.backward(grad_output_pt)
        return pt_tensor.grad

    def forward_mindspore_impl(self, ms_tensor):
        net = MSNet(self.output_size)
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        out = net(ms_tensor)
        return out

    def grad_mindspore_impl(self, ms_tensor):
        net = MSNet(self.output_size)
        grad_output_ms = ms.tensor(self.grad_output_np)
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")
        grad = grad_net(ms_tensor, grad_output_ms)
        return grad[0]


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_adaptive_avg_pool3d_standard(mode):
    """
    Feature: Standard forward and backward functionality test
    Description: Test basic functionality of mint.nn.functional.adaptive_avg_pool3d
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4, 4, 4), dtype)
    output_size = (2, 2, 2)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    test_module = TestModule(output_size)

    expect = test_module.forward_pytorch_impl(pt_tensor)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensor)
        ms_grad = test_module.grad_mindspore_impl(ms_tensor)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('output_size', [(3, 2, 2), (2, 3, 2), 2])
def test_adaptive_avg_pool3d_different_output_sizes(mode, output_size):
    """
    Feature: Different output sizes
    Description: Test adaptive_avg_pool3d on different output_sizes (int and tuple)
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 5, 5, 5), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    test_module = TestModule(output_size)

    expect = test_module.forward_pytorch_impl(pt_tensor)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensor)
        ms_grad = test_module.grad_mindspore_impl(ms_tensor)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_adaptive_avg_pool3d_different_dtypes(mode, dtype):
    """
    Feature: Data types test
    Description: Test handling of supported data types (Float CPU only support)
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3, 4, 4, 4), dtype)
    output_size = (2, 2, 2)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    test_module = TestModule(output_size)

    expect = test_module.forward_pytorch_impl(pt_tensor)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensor)
        ms_grad = test_module.grad_mindspore_impl(ms_tensor)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [(3, 4, 4, 4), (2, 3, 4, 4, 4)])
def test_adaptive_avg_pool3d_4d_5d(mode, shape):
    """
    Feature: 4D and 5D tensor test
    Description: Test PyTorch supported dimensions (4D and 5D)
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input(shape, dtype)
    output_size = (2, 2, 2)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    test_module = TestModule(output_size)

    expect = test_module.forward_pytorch_impl(pt_tensor)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensor)
        ms_grad = test_module.grad_mindspore_impl(ms_tensor)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@pytest.mark.skip(reason="MindSpore frontend CheckInteger intercepts 0-dim shape before reaching plugin")
@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_adaptive_avg_pool3d_empty_tensor(mode):
    """
    Feature: Empty tensor test
    Description: Test handling of empty tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((0, 3, 4, 4, 4), dtype)
    output_size = (2, 2, 2)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    test_module = TestModule(output_size)

    expect = test_module.forward_pytorch_impl(pt_tensor)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensor)
        ms_grad = test_module.grad_mindspore_impl(ms_tensor)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_adaptive_avg_pool3d_non_contiguous(mode):
    """
    Feature: Non-contiguous tensor test
    Description: Test using mint.transpose to create non-contiguous inputs
    Expectation: Expect correct results
    """
    dtype = np.float32
    output_size = (2, 2, 2)
    # create shape (2, 4, 3, 5, 6)
    x_np = generate_random_input((2, 4, 3, 5, 6), dtype)
    pt_tensor = torch.tensor(x_np).transpose(1, 2) # shape (2, 3, 4, 5, 6)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_tensor_init = ms.tensor(x_np)
    ms_tensor = mint.transpose(ms_tensor_init, 1, 2) # shape (2, 3, 4, 5, 6)

    test_module = TestModule(output_size)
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
def test_adaptive_avg_pool3d_nan_inf(mode):
    """
    Feature: NaN and Inf values test
    Description: Test handling of NaN and Inf values
    Expectation: Expect correct results
    """
    x = np.array([[[[[1.0, np.nan], [3.0, 4.0]], [[5.0, 6.0], [np.inf, 8.0]]]]], dtype=np.float32)
    output_size = (1, 1, 1)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    test_module = TestModule(output_size)

    expect = test_module.forward_pytorch_impl(pt_tensor)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_adaptive_avg_pool3d_bf16(mode):
    """
    Feature: BFloat16 data type test
    Description: Test handling of BFloat16 data type
    Expectation: Expect correct results
    """
    dtype = ms.bfloat16
    x_np = generate_random_input((2, 3, 4, 4, 4), np.float32)
    output_size = (2, 2, 2)
    ms_tensor = ms.tensor(x_np, dtype=dtype)
    pt_tensor = torch.tensor(x_np, dtype=torch.bfloat16)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Forward
    net = MSNet(output_size)
    if mode == 'KBK':
        net = jit(net, backend="ms_backend", jit_level="O0")
    ms_output = net(ms_tensor)

    pt_output = F_pt.adaptive_avg_pool3d(pt_tensor, output_size)

    allclose_nparray(pt_output.detach().to(torch.float32).numpy(),
                     ms_output.to(ms.float32).asnumpy(), equal_nan=True)

    # Backward
    pt_tensor.requires_grad = True
    out = F_pt.adaptive_avg_pool3d(pt_tensor, output_size)
    grad_output_np = generate_random_input(out.shape, np.float32)
    grad_output_pt = torch.tensor(grad_output_np, dtype=torch.bfloat16)
    out.backward(grad_output_pt)
    expect_grad = pt_tensor.grad

    grad_output_ms = ms.tensor(grad_output_np, dtype=ms.bfloat16)
    grad_net = GradOfAllInputs(MSNet(output_size))
    grad_net.set_train()
    if mode == 'KBK':
        grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")
    ms_grad = grad_net(ms_tensor, grad_output_ms)

    allclose_nparray(expect_grad.detach().to(torch.float32).numpy(),
                     ms_grad[0].to(ms.float32).asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_adaptive_avg_pool3d_vmap(mode, batch_size):
    """
    Feature: Vmap support test
    Description: Test support for vmap using ms.vmap
    Expectation: Expect correct results
    """
    dtype = np.float32
    # Create batch data for vmap, shape: (batch_size, C, D, H, W) -> 5D
    # The inner net receives 4D tensors (C, D, H, W)
    x = generate_random_input((batch_size, 2, 4, 4, 4), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    output_size = (2, 2, 2)

    test_module = TestModule(output_size)
    expect = test_module.forward_pytorch_impl(pt_tensor)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    net = MSNet(output_size)
    vmap_net = ms.vmap(net, in_axes=0, out_axes=0)

    if mode == 'KBK':
        vmap_net = jit(vmap_net, backend="ms_backend", jit_level="O0")

    ms_output = vmap_net(ms_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        # The PyTorch output grad for a vmap scenario needs to be calculated manually on the batched tensor
        pt_tensor.requires_grad = True
        out = F_pt.adaptive_avg_pool3d(pt_tensor, output_size)
        tmp = np.random.randn(*list(out.shape))
        grad_output_np = np.array(tmp, out.detach().numpy().dtype)
        grad_output_pt = torch.tensor(grad_output_np)
        out.backward(grad_output_pt)
        expect_grad = pt_tensor.grad

        grad_output_ms = ms.tensor(grad_output_np)
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        vmap_grad_net = ms.vmap(grad_net, in_axes=(0, 0), out_axes=0)

        if mode == 'KBK':
            vmap_grad_net = jit(vmap_grad_net, backend="ms_backend", jit_level="O0")

        ms_grad = vmap_grad_net(ms_tensor, grad_output_ms)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad[0].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_adaptive_avg_pool3d_edge_cases(mode):
    """
    Feature: Edge cases test (Extreme values)
    Description: Test validation of extreme input value ranges
    Expectation: Expect correct results
    """
    # Extremely large values
    x_large = np.array([[[[[1e30, -1e30], [1e20, -1e20]]]]], dtype=np.float32)
    output_size = (1, 1, 1)
    ms_tensor = ms.tensor(x_large)
    pt_tensor = torch.tensor(x_large)
    test_module = TestModule(output_size)

    expect_large = test_module.forward_pytorch_impl(pt_tensor)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output_large = test_module.forward_mindspore_impl(ms_tensor)
    allclose_nparray(expect_large.detach().numpy(), ms_output_large.asnumpy(), equal_nan=True)
