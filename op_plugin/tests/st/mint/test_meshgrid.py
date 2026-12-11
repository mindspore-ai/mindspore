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
""" meshgrid op test case """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore.nn import Cell
from mindspore import mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward
import torch


def generate_random_input(shape, dtype):
    """Generate random input data for testing using small integers to avoid float precision diffs"""
    if dtype in [np.complex64, np.complex128]:
        real = np.random.randint(-5, 5, size=shape)
        imag = np.random.randint(-5, 5, size=shape)
        return (real + 1j * imag).astype(dtype)
    if dtype == np.bool_:
        return np.random.choice([True, False], size=shape)
    return np.random.randint(-5, 5, size=shape).astype(dtype)


class MSNet(Cell):
    """MindSpore network for meshgrid operation"""
    def __init__(self, indexing='ij'):
        super().__init__()
        self.indexing = indexing

    def construct(self, *inputs):
        return mint.meshgrid(*inputs, indexing=self.indexing)


class MSNetDefaultConfig(Cell):
    """MindSpore network for meshgrid operation using default indexing parameter"""
    def construct(self, *inputs):
        return mint.meshgrid(*inputs)


class GradNet(Cell):
    """MindSpore network for computing gradients with multiple output sens"""
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.grad_op = ms.ops.GradOperation(get_all=True, sens_param=True)

    def construct(self, *inputs_and_sens):
        inputs = inputs_and_sens[:-1]
        sens = inputs_and_sens[-1]
        return self.grad_op(self.net)(*inputs, sens)


class TestModule():
    """Test module for comparing PyTorch and MindSpore implementations"""

    def __init__(self):
        """Initialize the test module"""
        self.pt_forward_out = None
        self.grad_outputs_np = None

    def forward_pytorch_impl(self, tensors, indexing='ij'):
        """Calculate PyTorch forward."""
        if indexing is None:
            self.pt_forward_out = torch.meshgrid(*tensors)
        else:
            self.pt_forward_out = torch.meshgrid(*tensors, indexing=indexing)
        return self.pt_forward_out

    def grad_pytorch_impl(self, tensors, indexing='ij'):
        """Calculate PyTorch backward."""
        for t in tensors:
            t.requires_grad = True
        if indexing is None:
            out = torch.meshgrid(*tensors)
        else:
            out = torch.meshgrid(*tensors, indexing=indexing)

        self.grad_outputs_np = []
        for o in out:
            # Use small integers to prevent floating point summation drift in backward pass
            grad = np.random.randint(-5, 5, size=list(o.shape))
            if o.is_complex():
                grad = grad + 1j * np.random.randint(-5, 5, size=list(o.shape))
            if o.dtype == torch.bfloat16:
                grad = grad.astype(np.float32)
            else:
                grad = grad.astype(o.detach().numpy().dtype)
            self.grad_outputs_np.append(grad)

        grad_outputs_pt = []
        for g, o in zip(self.grad_outputs_np, out):
            grad_outputs_pt.append(torch.tensor(g, dtype=o.dtype))

        torch.autograd.backward(out, grad_outputs_pt)
        return [x.grad for x in tensors]

    def forward_mindspore_impl(self, tensors, indexing='ij'):
        """Calculate MindSpore forward."""
        net = MSNet(indexing=indexing) if indexing is not None else MSNetDefaultConfig()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        out = net(*tensors)
        return out

    def grad_mindspore_impl(self, tensors, indexing='ij'):
        """Calculate MindSpore backward."""
        net = MSNet(indexing=indexing) if indexing is not None else MSNetDefaultConfig()
        grad_outputs_ms = []
        for g, pt_o in zip(self.grad_outputs_np, self.pt_forward_out):
            if pt_o.dtype == torch.bfloat16:
                grad_outputs_ms.append(ms.tensor(g, dtype=ms.bfloat16))
            else:
                grad_outputs_ms.append(ms.tensor(g))
        grad_outputs_ms = tuple(grad_outputs_ms)

        grad_net = GradNet(net)
        grad_net.set_train()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")
        grad = grad_net(*tensors, grad_outputs_ms)
        return list(grad)


def set_mode(mode):
    """Set execution mode for MindSpore"""
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('indexing', ['ij', 'xy'])
def test_meshgrid_standard(mode, indexing):
    """
    Feature: Standard forward and backward functionality test
    Description: Test basic functionality of mint.meshgrid function with ij and xy indexing
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((3,), dtype)
    y = generate_random_input((4,), dtype)
    z = generate_random_input((5,), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y), ms.tensor(z)]
    pt_tensors = [torch.tensor(x), torch.tensor(y), torch.tensor(z)]

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, indexing)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, indexing)

    for e, m in zip(expect, ms_output):
        allclose_nparray(e.detach().numpy(), m.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, indexing)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, indexing)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_meshgrid_default_indexing(mode):
    """
    Feature: Default indexing functionality test
    Description: Test default behavior of mint.meshgrid function
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((3,), dtype)
    y = generate_random_input((4,), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, None)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, None)

    for e, m in zip(expect, ms_output):
        allclose_nparray(e.detach().numpy(), m.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, None)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, None)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype_pair', [
    (ms.float16, torch.float16, np.float16),
    (ms.float32, torch.float32, np.float32),
    (ms.float64, torch.float64, np.float64),
    (ms.int32, torch.int32, np.int32),
    (ms.int64, torch.int64, np.int64),
    (ms.bool_, torch.bool, np.bool_),
    (ms.complex64, torch.complex64, np.complex64),
    (ms.complex128, torch.complex128, np.complex128),
    (ms.bfloat16, torch.bfloat16, np.float32)
])
def test_meshgrid_all_dtypes(mode, dtype_pair):
    """
    Feature: All data types test
    Description: Test mint.meshgrid handling of all supported data types
    Expectation: Expect correct results
    """
    ms_dt, pt_dt, np_dt = dtype_pair
    x_np = generate_random_input((3,), np_dt)
    y_np = generate_random_input((4,), np_dt)
    ms_tensors = [ms.tensor(x_np, dtype=ms_dt), ms.tensor(y_np, dtype=ms_dt)]
    pt_tensors = [torch.tensor(x_np, dtype=pt_dt), torch.tensor(y_np, dtype=pt_dt)]

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 'ij')

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 'ij')

    for e, m in zip(expect, ms_output):
        allclose_nparray(e.to(torch.float32).detach().numpy(),
                         m.to(ms.float32).asnumpy(), rtol=0, atol=0, equal_nan=True)

    if needs_backward(np_dt):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 'ij')
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 'ij')
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.to(torch.float32).detach().numpy(),
                             ms_g.to(ms.float32).asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_meshgrid_empty_tensor(mode):
    """
    Feature: Empty tensor test
    Description: Test mint.meshgrid handling of empty tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((0,), dtype)
    y = generate_random_input((4,), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 'ij')

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 'ij')

    for e, m in zip(expect, ms_output):
        allclose_nparray(e.detach().numpy(), m.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 'ij')
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 'ij')
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('num_tensors', [2, 4, 8])
def test_meshgrid_1_to_8_tensors(mode, num_tensors):
    """
    Feature: Variable quantity of tensors test
    Description: Test mint.meshgrid handling of 1 to 8 input tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    size = 2 if num_tensors >= 6 else 3
    ms_tensors = [ms.tensor(generate_random_input((size,), dtype)) for _ in range(num_tensors)]
    pt_tensors = [torch.tensor(t.asnumpy()) for t in ms_tensors]

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 'ij')

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 'ij')

    for e, m in zip(expect, ms_output):
        allclose_nparray(e.detach().numpy(), m.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 'ij')
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 'ij')
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_meshgrid_nan_inf(mode):
    """
    Feature: NaN and Inf values test
    Description: Test mint.meshgrid handling of NaN and Inf values
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = np.array([1.0, np.nan, 3.0], dtype=dtype)
    y = np.array([np.inf, 5.0, -np.inf], dtype=dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 'ij')

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 'ij')

    for e, m in zip(expect, ms_output):
        allclose_nparray(e.detach().numpy(), m.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 'ij')
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 'ij')
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_meshgrid_non_contiguous(mode):
    """
    Feature: Non-contiguous inputs test
    Description: Test mint.meshgrid handling of non-contiguous tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    # Use integers for non-contiguous base to ensure strict 0 diffs
    x_base = np.random.randint(-5, 5, size=(4, 3)).astype(dtype)
    y_base = np.random.randint(-5, 5, size=(5, 4)).astype(dtype)

    pt_x_base = torch.tensor(x_base)
    pt_x = pt_x_base.transpose(0, 1)[0]
    pt_y_base = torch.tensor(y_base)
    pt_y = pt_y_base.transpose(0, 1)[0]
    assert not pt_x.is_contiguous()

    ms_x_base = ms.tensor(x_base)
    ms_x = mint.transpose(ms_x_base, 0, 1)[0]
    ms_y_base = ms.tensor(y_base)
    ms_y = mint.transpose(ms_y_base, 0, 1)[0]
    assert not ms_x.is_contiguous()

    ms_tensors = [ms_x, ms_y]
    pt_tensors = [pt_x, pt_y]

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 'ij')
    ms_output = test_module.forward_mindspore_impl(ms_tensors, 'ij')

    for e, m in zip(expect, ms_output):
        allclose_nparray(e.detach().numpy(), m.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 'ij')
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 'ij')
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_meshgrid_vmap_support(mode, batch_size):
    """
    Feature: Vmap support test
    Description: Test mint.meshgrid support for vmap and backward calculation
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((batch_size, 3), dtype)
    y = generate_random_input((batch_size, 4), dtype)

    pt_x, pt_y = torch.tensor(x, requires_grad=True), torch.tensor(y, requires_grad=True)
    pt_vmap = torch.vmap(lambda a, b: torch.meshgrid(a, b, indexing='ij'))
    pt_out = pt_vmap(pt_x, pt_y)

    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    ms_net = MSNet(indexing='ij')

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    vmap_net = ms.vmap(ms_net, in_axes=(0, 0))
    if ms.context.get_context('mode') == ms.GRAPH_MODE:
        vmap_net = jit(vmap_net, backend="ms_backend", jit_level="O0")
    ms_out = vmap_net(ms_x, ms_y)

    for p, m in zip(pt_out, ms_out):
        allclose_nparray(p.detach().numpy(), m.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        # Use small integers to prevent floating point summation drift in vmap backward pass
        grad_outs_np = [np.random.randint(-5, 5, size=list(o.shape)).astype(
            o.detach().numpy().dtype) for o in pt_out]
        grad_outs_pt = [torch.tensor(g) for g in grad_outs_np]
        torch.autograd.backward(pt_out, grad_outs_pt)
        pt_grads = [pt_x.grad, pt_y.grad]

        grad_outs_ms = tuple(ms.tensor(g) for g in grad_outs_np)
        vmap_grad_net = GradNet(vmap_net)
        vmap_grad_net.set_train()
        if ms.context.get_context('mode') == ms.GRAPH_MODE:
            vmap_grad_net = jit(vmap_grad_net, backend="ms_backend", jit_level="O0")

        ms_grads = vmap_grad_net(ms_x, ms_y, grad_outs_ms)
        for p, m in zip(pt_grads, ms_grads):
            allclose_nparray(p.detach().numpy(), m.asnumpy(), rtol=0, atol=0, equal_nan=True)
