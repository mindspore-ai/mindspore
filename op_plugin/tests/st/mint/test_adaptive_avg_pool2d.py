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
"""adaptive_avg_pool2d op test case."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F_pt

import mindspore as ms
from mindspore import jit, mint
from mindspore.nn import Cell
from tests.utils.grad import GradOfAllInputs
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate random input data for testing."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def set_mode(mode):
    """Set MindSpore execution mode for tests."""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


class MSNet(Cell):
    """MindSpore network for adaptive_avg_pool2d operation."""
    def __init__(self, output_size):
        super().__init__()
        self.pool = mint.nn.AdaptiveAvgPool2d(output_size)

    def construct(self, x):
        return self.pool(x)


class TestModule:
    """Test module for comparing PyTorch and MindSpore implementations."""
    def __init__(self, output_size):
        self.output_size = output_size
        self.grad_output_np = None
        self.pt_forward_out = None

    def forward_pytorch_impl(self, pt_tensor):
        self.pt_forward_out = F_pt.adaptive_avg_pool2d(pt_tensor, self.output_size)
        return self.pt_forward_out

    def grad_pytorch_impl(self, pt_tensor):
        pt_tensor.requires_grad = True
        out = F_pt.adaptive_avg_pool2d(pt_tensor, self.output_size)
        self.grad_output_np = np.array(np.random.randn(*list(out.shape)), out.detach().numpy().dtype)
        out.backward(torch.tensor(self.grad_output_np))
        return pt_tensor.grad

    def forward_mindspore_impl(self, ms_tensor):
        net = MSNet(self.output_size)
        if ms.get_context("mode") == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        return net(ms_tensor)

    def grad_mindspore_impl(self, ms_tensor):
        net = MSNet(self.output_size)
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        if ms.get_context("mode") == ms.GRAPH_MODE:
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")
        grad = grad_net(ms_tensor, ms.tensor(self.grad_output_np))
        return grad[0]


def run_forward_backward_check(mode, x_np, output_size, compare_dtype=None):
    """Compare forward and backward between MindSpore and PyTorch."""
    set_mode(mode)
    ms_tensor = ms.tensor(x_np) if compare_dtype is None else ms.tensor(x_np, dtype=compare_dtype)
    pt_dtype = torch.float32 if x_np.dtype == np.float32 else torch.float64
    if compare_dtype == ms.bfloat16:
        pt_dtype = torch.bfloat16
    pt_tensor = torch.tensor(x_np, dtype=pt_dtype)
    test_module = TestModule(output_size)
    expect = test_module.forward_pytorch_impl(pt_tensor)
    ms_output = test_module.forward_mindspore_impl(ms_tensor)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    expect_grad = test_module.grad_pytorch_impl(pt_tensor)
    ms_grad = test_module.grad_mindspore_impl(ms_tensor)
    allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_adaptive_avg_pool2d_standard(mode):
    """
    Feature: adaptive_avg_pool2d standard forward/backward.
    Description: Test mint.nn.AdaptiveAvgPool2d on a regular 4D input in pynative and KBK modes.
    Expectation: Forward and backward results are exactly equal to PyTorch.
    """
    x = generate_random_input((2, 3, 6, 8), np.float32)
    run_forward_backward_check(mode, x, (3, 4))


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("output_size", [(1, 1), (3, 2), 2, (7, 5)])
def test_adaptive_avg_pool2d_different_output_sizes(mode, output_size):
    """
    Feature: adaptive_avg_pool2d output_size variants.
    Description: Test tuple/int output_size settings in pynative and KBK modes.
    Expectation: Forward and backward results are exactly equal to PyTorch.
    """
    # Use 4x4 integer-like data so global average (1,1) is exactly representable in float32.
    x = np.random.randint(-8, 9, size=(2, 3, 4, 4)).astype(np.float32)
    run_forward_backward_check(mode, x, output_size)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_adaptive_avg_pool2d_different_dtypes(mode, dtype):
    """
    Feature: adaptive_avg_pool2d dtype coverage.
    Description: Test float32 and float64 inputs in pynative and KBK modes.
    Expectation: Forward and backward results are exactly equal to PyTorch.
    """
    x = generate_random_input((2, 3, 6, 6), dtype)
    run_forward_backward_check(mode, x, (3, 3))


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [(3, 6, 6), (2, 3, 6, 6)])
def test_adaptive_avg_pool2d_dims(mode, shape):
    """
    Feature: adaptive_avg_pool2d input rank coverage.
    Description: Test supported 3D and 4D input shapes in pynative and KBK modes.
    Expectation: Forward and backward results are exactly equal to PyTorch.
    """
    x = generate_random_input(shape, np.float32)
    run_forward_backward_check(mode, x, (2, 2))


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_adaptive_avg_pool2d_non_contiguous(mode):
    """
    Feature: adaptive_avg_pool2d non-contiguous input support.
    Description: Construct non-contiguous input via mint.transpose and compare with PyTorch transpose input.
    Expectation: Forward and backward results are exactly equal to PyTorch.
    """
    x_np = generate_random_input((2, 3, 7, 5), np.float32)
    set_mode(mode)
    ms_x = mint.transpose(ms.tensor(x_np), 2, 3)
    pt_x = torch.tensor(x_np).transpose(2, 3)
    assert not ms_x.is_contiguous()
    assert not pt_x.is_contiguous()
    output_size = (3, 2)
    test_module = TestModule(output_size)
    expect = test_module.forward_pytorch_impl(pt_x)
    ms_output = test_module.forward_mindspore_impl(ms_x)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    expect_grad = test_module.grad_pytorch_impl(pt_x)
    ms_grad = test_module.grad_mindspore_impl(ms_x)
    allclose_nparray(expect_grad.detach().numpy(), ms_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_adaptive_avg_pool2d_nan_inf(mode):
    """
    Feature: adaptive_avg_pool2d special value handling.
    Description: Test input containing inf and nan in pynative and KBK modes.
    Expectation: Forward and backward results are exactly equal to PyTorch with equal_nan=True.
    """
    x_np = np.array([[[[1.0, np.nan, 3.0], [4.0, 5.0, 6.0], [np.inf, 8.0, 9.0]]]], dtype=np.float32)
    run_forward_backward_check(mode, x_np, (2, 2))


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_adaptive_avg_pool2d_value_ranges(mode):
    """
    Feature: adaptive_avg_pool2d value range coverage.
    Description: Test tiny, large, zero, and signed values in pynative and KBK modes.
    Expectation: Forward and backward results are exactly equal to PyTorch.
    """
    x_np = np.array([[[[1e-12, -1e-12, 1e-6], [1e6, -1e6, 0.0], [1.0, -1.0, 1e3]]]], dtype=np.float32)
    run_forward_backward_check(mode, x_np, (2, 2))


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_adaptive_avg_pool2d_dynamic_shape(mode):
    """
    Feature: adaptive_avg_pool2d dynamic shape support.
    Description: Run two different input shapes under the same test path in pynative and KBK modes.
    Expectation: Forward and backward results are exactly equal to PyTorch for each shape.
    """
    set_mode(mode)
    for shape in [(2, 3, 5, 5), (4, 3, 6, 7)]:
        x = generate_random_input(shape, np.float32)
        run_forward_backward_check(mode, x, (3, 3))


@pytest.mark.skip(reason="MindSpore frontend CheckInteger intercepts 0-dim shape before reaching plugin")
@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_adaptive_avg_pool2d_empty_tensor(mode):
    """
    Feature: adaptive_avg_pool2d empty tensor behavior.
    Description: Keep empty tensor case for coverage record; this case is intercepted by frontend checks.
    Expectation: Test is skipped with documented reason before plugin execution.
    """
    x_np = generate_random_input((0, 3, 6, 6), np.float32)
    run_forward_backward_check(mode, x_np, (3, 3))


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_adaptive_avg_pool2d_functional(mode):
    """
    Feature: adaptive_avg_pool2d functional interface.
    Description: Test mint.nn.functional.adaptive_avg_pool2d forward and backward in pynative and KBK modes.
    Expectation: Forward and backward results are exactly equal to PyTorch.
    """
    x_np = generate_random_input((2, 3, 6, 6), np.float32)
    set_mode(mode)
    x_ms = ms.tensor(x_np)
    x_pt = torch.tensor(x_np)
    output_size = (2, 2)
    expect = F_pt.adaptive_avg_pool2d(x_pt, output_size)
    if mode == "KBK":
        @jit(backend="ms_backend", jit_level="O0")
        def ms_func(x, out_size):
            return mint.nn.functional.adaptive_avg_pool2d(x, out_size)
        out = ms_func(x_ms, output_size)
    else:
        out = mint.nn.functional.adaptive_avg_pool2d(x_ms, output_size)
    allclose_nparray(expect.detach().numpy(), out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    x_pt_grad = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    out_pt_grad = F_pt.adaptive_avg_pool2d(x_pt_grad, output_size)
    grad_output_np = np.array(np.random.randn(*list(out_pt_grad.shape)), out_pt_grad.detach().numpy().dtype)
    out_pt_grad.backward(torch.tensor(grad_output_np, dtype=torch.float32))
    class FuncNet(Cell):
        def __init__(self, out_size):
            super().__init__()
            self.out_size = out_size
        def construct(self, x):
            return mint.nn.functional.adaptive_avg_pool2d(x, self.out_size)
    grad_net = GradOfAllInputs(FuncNet(output_size))
    grad_net.set_train()
    if mode == "KBK":
        grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")
    ms_grad = grad_net(x_ms, ms.tensor(grad_output_np))
    allclose_nparray(x_pt_grad.grad.detach().numpy(), ms_grad[0].asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_adaptive_avg_pool2d_vmap(mode, batch_size):
    """
    Feature: adaptive_avg_pool2d vmap support.
    Description: Test vmap forward and backward for batch sizes 8/16/32/64/128 in pynative and KBK modes.
    Expectation: vmap forward and backward results are exactly equal to PyTorch.
    """
    set_mode(mode)
    x_np = generate_random_input((batch_size, 3, 6, 6), np.float32)
    x_ms = ms.tensor(x_np)
    x_pt = torch.tensor(x_np)
    output_size = (3, 3)
    def fwd(x):
        return mint.nn.functional.adaptive_avg_pool2d(x, output_size)
    ms_vmap = ms.vmap(fwd, in_axes=0, out_axes=0)
    if mode == "KBK":
        ms_vmap = jit(ms_vmap, backend="ms_backend", jit_level="O0")
    ms_out = ms_vmap(x_ms)
    expect = torch.vmap(lambda t: F_pt.adaptive_avg_pool2d(t, output_size))(x_pt)
    allclose_nparray(expect.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    x_pt_grad = torch.tensor(x_np, requires_grad=True)
    out_pt = torch.vmap(lambda t: F_pt.adaptive_avg_pool2d(t, output_size))(x_pt_grad)
    grad_output_np = np.array(np.random.randn(*list(out_pt.shape)), out_pt.detach().numpy().dtype)
    out_pt.backward(torch.tensor(grad_output_np))
    grad_net = GradOfAllInputs(MSNet(output_size))
    grad_net.set_train()
    vmap_grad_net = ms.vmap(grad_net, in_axes=(0, 0), out_axes=0)
    if mode == "KBK":
        vmap_grad_net = jit(vmap_grad_net, backend="ms_backend", jit_level="O0")
    ms_grad = vmap_grad_net(x_ms, ms.tensor(grad_output_np))
    allclose_nparray(x_pt_grad.grad.detach().numpy(), ms_grad[0].asnumpy(), rtol=0, atol=0, equal_nan=True)
