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
""" reciprocal op test case """
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore.nn import Cell
from mindspore import mint, jit, ops, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward
from tests.utils.grad import GradOfAllInputs


def generate_random_input(shape, dtype):
    """
    Generate random input data for testing reciprocal
    Avoid 0 to prevent inf and nan in standard tests.
    """
    if dtype == np.bool_:
        return np.random.choice([True, False], shape)
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(1, 100, shape).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        real = np.random.uniform(1.0, 5.0, shape)
        imag = np.random.uniform(1.0, 5.0, shape)
        return (real + 1j * imag).astype(dtype)
    return np.random.uniform(1.0, 5.0, shape).astype(dtype)


class MSNet(Cell):
    """MindSpore network for reciprocal operation"""
    def construct(self, x):
        return mint.reciprocal(x)


class TestModule():
    """Test module for comparing PyTorch and MindSpore implementations"""

    def __init__(self):
        self.pt_forward_out = None
        self.grad_output_np = None

    def forward_pytorch_impl(self, pt_tensor):
        """Pytorch forward implementation"""
        self.pt_forward_out = torch.reciprocal(pt_tensor)
        return self.pt_forward_out

    def grad_pytorch_impl(self, pt_tensor):
        """Pytorch gradient implementation"""
        pt_tensor = pt_tensor.detach().requires_grad_(True)
        out = torch.reciprocal(pt_tensor)

        tmp = np.random.randn(*list(self.pt_forward_out.shape))
        if pt_tensor.is_complex():
            tmp = tmp + 1j * np.random.randn(*list(self.pt_forward_out.shape))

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
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")
        grad = grad_net(ms_tensor, grad_output_ms)
        return grad[0]


def set_context_by_mode(mode):
    """Set MindSpore context by execution mode."""
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def reciprocal_forward_func(x):
    """MindSpore reciprocal forward."""
    return mint.reciprocal(x)


def reciprocal_backward_func(x):
    """MindSpore reciprocal backward."""
    return ops.grad(reciprocal_forward_func, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),
    (5,),
    (3, 4),
    (2, 3, 4),
    (2, 2, 2, 2),
    (2, 2, 2, 2, 2),
    (2, 2, 2, 2, 2, 2),
    (2, 1, 2, 1, 2, 1, 2),
    (2, 2, 1, 2, 1, 2, 1, 2)
])
def test_reciprocal_0d_to_8d(mode, shape):
    """
    Feature: 0D-8D tensor reciprocal test
    Description: Test mint.reciprocal handling of 0D to 8D tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input(shape, dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)

    test_module = TestModule()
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


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.float16, np.int32, np.int64, np.complex64, np.complex128])
def test_reciprocal_all_dtypes(mode, dtype):
    """
    Feature: All data types reciprocal test
    Description: Test mint.reciprocal handling of all supported data types
    Expectation: Expect correct results
    """
    x = generate_random_input((4, 5), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensor)

    set_context_by_mode(mode)

    ms_output = test_module.forward_mindspore_impl(ms_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensor)
        ms_grad = test_module.grad_mindspore_impl(ms_tensor)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_reciprocal_empty_tensor(mode):
    """
    Feature: Empty tensor reciprocal test
    Description: Test mint.reciprocal handling of empty tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((0, 3, 4), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensor)

    set_context_by_mode(mode)

    ms_output = test_module.forward_mindspore_impl(ms_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensor)
        ms_grad = test_module.grad_mindspore_impl(ms_tensor)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_reciprocal_nan_inf(mode):
    """
    Feature: NaN, Inf and Zero values test
    Description: Test mint.reciprocal handling of boundary values
    Expectation: Expect correct results
    """
    x = np.array([-1.0, 0.0, 1.0, np.nan, np.inf, -np.inf], dtype=np.float32)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensor)

    set_context_by_mode(mode)

    ms_output = test_module.forward_mindspore_impl(ms_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    expect_grad = test_module.grad_pytorch_impl(pt_tensor)
    ms_grad = test_module.grad_mindspore_impl(ms_tensor)
    allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_reciprocal_non_contiguous(mode):
    """
    Feature: Non-contiguous tensor test
    Description: Test mint.reciprocal handling of non-contiguous inputs
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((3, 4, 5), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)

    # Make tensors non-contiguous using transpose.
    ms_tensor = mint.transpose(ms_tensor, 1, 0)
    pt_tensor = torch.transpose(pt_tensor, 1, 0)
    assert not ms_tensor.is_contiguous()
    assert not pt_tensor.is_contiguous()

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensor)

    set_context_by_mode(mode)

    ms_output = test_module.forward_mindspore_impl(ms_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensor)
        ms_grad = test_module.grad_mindspore_impl(ms_tensor)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_reciprocal_input_range(mode):
    """
    Feature: Extreme input range validation test
    Description: Test mint.reciprocal validation of extreme large and small values
    Expectation: Expect correct results
    """
    # Keep extremes while avoiding fp32 denormal gradients that KBK may flush to signed zero.
    x = np.array([1e18, -1e18, 1e-20, -1e-20], dtype=np.float32)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensor)

    set_context_by_mode(mode)

    ms_output = test_module.forward_mindspore_impl(ms_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    expect_grad = test_module.grad_pytorch_impl(pt_tensor)
    ms_grad = test_module.grad_mindspore_impl(ms_tensor)
    allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_reciprocal_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for reciprocal operator.
    Description: test reciprocal with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation and shape info is correctly handled.
    """
    set_context_by_mode(mode)
    base_shapes = [
        (None, 3),
        (5, None),
        (None, None),
        (2, None, 4)
    ]
    if has_dynamic_rank:
        base_shapes.extend([
            (None,),
            (3, None, None, 2)
        ])

    for dynamic_shape in base_shapes:
        concrete_shape = tuple(np.random.randint(1, 11) if dim is None else dim for dim in dynamic_shape)
        x = generate_random_input(concrete_shape, np.float32)
        ms_tensor = ms.tensor(x)
        pt_tensor = torch.tensor(x)

        test_module = TestModule()
        expect = test_module.forward_pytorch_impl(pt_tensor)
        ms_output = test_module.forward_mindspore_impl(ms_tensor)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
        assert ms_output.shape == concrete_shape

        expect_grad = test_module.grad_pytorch_impl(pt_tensor)
        ms_grad = test_module.grad_mindspore_impl(ms_tensor)
        allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)
        assert ms_grad.shape == concrete_shape


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_reciprocal_bf16(mode):
    """
    Feature: bf16 dtype support for reciprocal operator.
    Description: test reciprocal with bf16 dtype.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    set_context_by_mode(mode)
    x = generate_random_input((3, 3), np.float32)
    ms_x = ms.Tensor(x, dtype=ms.bfloat16)
    pt_x = torch.tensor(x, dtype=torch.bfloat16, requires_grad=True)

    if mode == 'pynative':
        ms_output = reciprocal_forward_func(ms_x).astype(ms.float32)
        ms_grad = reciprocal_backward_func(ms_x).astype(ms.float32)
    else:
        ms_output = jit(reciprocal_forward_func, backend="ms_backend", jit_level="O0")(ms_x).astype(ms.float32)
        ms_grad = jit(reciprocal_backward_func, backend="ms_backend", jit_level="O0")(ms_x).astype(ms.float32)

    pt_output = torch.reciprocal(pt_x)
    pt_output.backward(torch.ones_like(pt_output, dtype=torch.bfloat16))
    expect = pt_output.to(torch.float32)
    expect_grad = pt_x.grad.to(torch.float32)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_reciprocal_vmap_support(mode, batch_size):
    """
    Feature: Vmap support test
    Description: Test mint.reciprocal support for vmap
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((batch_size, 4, 5), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensor)

    set_context_by_mode(mode)

    net = MSNet()
    vmap_net = vmap(net, in_axes=0, out_axes=0)

    if ms.get_context('mode') == ms.GRAPH_MODE:
        vmap_net = jit(vmap_net, backend="ms_backend", jit_level="O0")

    ms_output = vmap_net(ms_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    pt_tensor_grad = torch.tensor(x, requires_grad=True)
    expect_grad_out = torch.reciprocal(pt_tensor_grad)
    expect_grad_out.backward(torch.ones_like(expect_grad_out))
    expect_grad = pt_tensor_grad.grad

    def forward_fn(x_):
        return vmap_net(x_).sum()

    ms_grad = ops.grad(forward_fn, (0,))(ms_tensor)
    allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), equal_nan=True)
