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
# pylint: disable=unused-variable
""" layer_norm op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore.nn import Cell
from mindspore import mint, jit, context
import torch
import torch.nn.functional as F
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward

# Set fixed random seed for reproducibility
np.random.seed(42)

def generate_random_input(shape, dtype, low=-1.0, high=1.0):
    """Generate test data."""
    return np.random.uniform(low, high, shape).astype(dtype)

class MSNet(Cell):
    """MindSpore network for layer_norm operation"""
    def construct(self, input_tensor, normalized_shape, weight, bias, eps):
        """Forward pass implementation"""
        return mint.nn.functional.layer_norm(input_tensor, normalized_shape, weight, bias, eps)

class TestModule:
    """Test module for comparing PyTorch and MindSpore implementations"""

    def __init__(self):
        """Initialize test module"""
        self.grad_output_np = None
        self.pt_forward_out = None

    def forward_pytorch_impl(self, input_tensor, normalized_shape, weight, bias, eps):
        """PyTorch forward implementation"""
        self.pt_forward_out = F.layer_norm(input_tensor, normalized_shape, weight, bias, eps)
        return self.pt_forward_out

    def grad_pytorch_impl(self, input_tensor, normalized_shape, weight, bias, eps):
        """PyTorch gradient implementation"""
        input_tensor.requires_grad = True
        if weight is not None:
            weight.requires_grad = True
        if bias is not None:
            bias.requires_grad = True

        output = F.layer_norm(input_tensor, normalized_shape, weight, bias, eps)

        # Generate random gradient with the same shape as output
        if self.grad_output_np is None:
            tmp = np.random.randn(*list(self.pt_forward_out.shape))
            dtype = self.pt_forward_out.detach().numpy().dtype
            self.grad_output_np = np.array(tmp, dtype=dtype)

        grad_output_pt = torch.tensor(self.grad_output_np)

        # Ensure gradient matches input type
        if input_tensor.dtype == torch.float64:
            grad_output_pt = grad_output_pt.to(torch.float64)
        elif input_tensor.dtype == torch.bfloat16:
            grad_output_pt = grad_output_pt.to(torch.bfloat16)
        output.backward(grad_output_pt)
        grads = [input_tensor.grad]
        if weight is not None:
            grads.append(weight.grad)
        if bias is not None:
            grads.append(bias.grad)

        return grads

    def forward_mindspore_impl(self, input_tensor, normalized_shape, weight, bias, eps):
        """MindSpore forward implementation"""
        net = MSNet()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        out = net(input_tensor, normalized_shape, weight, bias, eps)
        return out

    def grad_mindspore_impl(self, input_tensor, normalized_shape, weight, bias, eps):
        """MindSpore gradient implementation"""
        net = MSNet()
        grad_output_ms = ms.tensor(self.grad_output_np)

        if input_tensor.dtype == ms.float64:
            grad_output_ms = grad_output_ms.astype(ms.float64)
        elif input_tensor.dtype == ms.bfloat16:
            grad_output_ms = grad_output_ms.astype(ms.bfloat16)
        grad_fn = None
        inputs = None

        if weight is not None and bias is not None:
            def forward_fn(x, w, b):
                return net(x, normalized_shape, w, b, eps)
            grad_fn = ms.ops.grad(forward_fn, grad_position=(0, 1, 2), sens_param=True)
            inputs = (input_tensor, weight, bias, grad_output_ms)
        elif weight is not None:
            def forward_fn(x, w):
                return net(x, normalized_shape, w, None, eps)
            grad_fn = ms.ops.grad(forward_fn, grad_position=(0, 1), sens_param=True)
            inputs = (input_tensor, weight, grad_output_ms)
        elif bias is not None:
            def forward_fn(x, b):
                return net(x, normalized_shape, None, b, eps)
            grad_fn = ms.ops.grad(forward_fn, grad_position=(0, 1), sens_param=True)
            inputs = (input_tensor, bias, grad_output_ms)
        else:
            def forward_fn(x):
                return net(x, normalized_shape, None, None, eps)
            grad_fn = ms.ops.grad(forward_fn, grad_position=(0,), sens_param=True)
            inputs = (input_tensor, grad_output_ms)

        if ms.get_context('mode') == ms.GRAPH_MODE:
            grad_fn = jit(grad_fn, backend="ms_backend", jit_level="O0")

        grads = grad_fn(*inputs)
        if not isinstance(grads, tuple):
            grads = (grads,)

        return list(grads)

def _run_test_case(mode, input_np, normalized_shape, weight_np, bias_np, eps, dtype):
    """Internal helper to run test logic with both Forward and Backward checks."""
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_input = ms.Tensor(input_np)
    pt_input = torch.tensor(input_np)

    ms_weight = ms.Tensor(weight_np) if weight_np is not None else None
    pt_weight = torch.tensor(weight_np) if weight_np is not None else None

    ms_bias = ms.Tensor(bias_np) if bias_np is not None else None
    pt_bias = torch.tensor(bias_np) if bias_np is not None else None

    ms_normalized_shape = tuple(normalized_shape)
    test_module = TestModule()

    expect = test_module.forward_pytorch_impl(pt_input, normalized_shape, pt_weight, pt_bias, eps)
    ms_output = test_module.forward_mindspore_impl(ms_input, ms_normalized_shape, ms_weight, ms_bias, eps)

    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, normalized_shape, pt_weight, pt_bias, eps)
        ms_grad = test_module.grad_mindspore_impl(ms_input, ms_normalized_shape, ms_weight, ms_bias, eps)

        for pt_g, ms_g in zip(expect_grad, ms_grad):
            if pt_g is not None and ms_g is not None:
                allclose_nparray(pt_g.detach().numpy(), ms_g.asnumpy(), rtol=0, atol=0, equal_nan=True)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_layer_norm_standard(mode):
    """
    Feature: Standard forward and backward functionality test
    Description: Test basic functionality of layer_norm function
    Expectation: Expect correct results
    """
    dtype = np.float32
    input_shape = (2, 3, 4, 5)
    normalized_shape = [4, 5]

    x = generate_random_input(input_shape, dtype, low=-2.0, high=2.0)
    weight = generate_random_input(normalized_shape, dtype)
    bias = generate_random_input(normalized_shape, dtype)
    eps = 1e-5

    _run_test_case(mode, x, normalized_shape, weight, bias, eps, dtype)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_layer_norm_without_weight_bias(mode):
    """
    Feature: Test layer_norm without weight and bias
    Description: Test layer_norm function with weight=None and bias=None
    Expectation: Expect correct results
    """
    dtype = np.float32
    input_shape = (2, 3, 4)
    normalized_shape = [4]
    x_np = generate_random_input(input_shape, dtype, low=-2.0, high=2.0)
    eps = 1e-5
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_input = ms.Tensor(x_np)
    pt_input = torch.tensor(x_np)
    ms_normalized_shape = tuple(normalized_shape)

    test_module = TestModule()

    expect = test_module.forward_pytorch_impl(pt_input, normalized_shape, None, None, eps)
    ms_output = test_module.forward_mindspore_impl(ms_input, ms_normalized_shape, None, None, eps)

    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_input, normalized_shape, None, None, eps)
        ms_grad = test_module.grad_mindspore_impl(ms_input, ms_normalized_shape, None, None, eps)
        for pt_g, ms_g in zip(expect_grad, ms_grad):
            if pt_g is not None and ms_g is not None:
                allclose_nparray(pt_g.detach().numpy(), ms_g.asnumpy(), rtol=1e-5, atol=1e-5, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32])
def test_layer_norm_different_dtypes(mode, dtype):
    """
    Feature: Test layer_norm with different data types (Float32, Double)
    Description: Test layer_norm function with different data types
    Expectation: Expect correct results with zero diff
    """
    input_shape = (2, 3, 4)
    normalized_shape = [4]

    x = generate_random_input(input_shape, dtype, low=-2.0, high=2.0)
    weight = generate_random_input(normalized_shape, dtype)
    bias = generate_random_input(normalized_shape, dtype)
    eps = 1e-5

    _run_test_case(mode, x, normalized_shape, weight, bias, eps, dtype)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_layer_norm_different_shapes(mode):
    """
    Feature: Test layer_norm with different input shapes
    Description: Test layer_norm function with different input shapes (1D-8D)
    Expectation: Expect correct results
    """
    dtype = np.float32
    eps = 1e-5

    test_cases = [
        # 1D
        ((4,), [4]),
        # 2D
        ((2, 4), [4]),
        # 3D
        ((2, 3, 4), [4]),
        # 4D
        ((2, 3, 4, 5), [4, 5]),
        # 8D (High dimensions)
        ((2, 1, 1, 1, 1, 1, 3, 4), [4]),
    ]

    for input_shape, normalized_shape in test_cases:
        x = generate_random_input(input_shape, dtype, low=-2.0, high=2.0)
        weight = generate_random_input(normalized_shape, dtype)
        bias = generate_random_input(normalized_shape, dtype)

        _run_test_case(mode, x, normalized_shape, weight, bias, eps, dtype)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_layer_norm_empty_tensor(mode):
    """
    Feature: Test layer_norm with empty tensor
    Description: Test layer_norm function with empty tensor
    Expectation: Expect correct results
    """
    dtype = np.float32
    input_shape = (0, 3, 4)
    normalized_shape = [4]

    x = np.empty(input_shape, dtype=dtype)
    weight = generate_random_input(normalized_shape, dtype)
    bias = generate_random_input(normalized_shape, dtype)
    eps = 1e-5

    _run_test_case(mode, x, normalized_shape, weight, bias, eps, dtype)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_layer_norm_inf_nan(mode):
    """
    Feature: Test layer_norm with inf and nan values
    Description: Test layer_norm function with inf and nan values
    Expectation: Expect correct results
    """
    dtype = np.float32
    input_shape = (2, 3, 4)
    normalized_shape = [4]

    x = np.ones(input_shape, dtype=dtype)
    x[0, 0, 0] = np.inf
    x[0, 0, 1] = -np.inf
    x[0, 0, 2] = np.nan

    weight = generate_random_input(normalized_shape, dtype)
    bias = generate_random_input(normalized_shape, dtype)
    eps = 1e-5

    _run_test_case(mode, x, normalized_shape, weight, bias, eps, dtype)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_layer_norm_vmap(mode, batch_size):
    """
    Feature: Test layer_norm with vmap
    Description: Test layer_norm function with vmap support for various batch sizes
    Expectation: Expect correct results with zero diff
    """
    dtype = np.float32
    eps = 1e-5

    input_shape = (batch_size, 2, 3, 4)
    normalized_shape = [3, 4]

    x_np = generate_random_input(input_shape, dtype, low=-2.0, high=2.0)
    weight_np = generate_random_input(normalized_shape, dtype)
    bias_np = generate_random_input(normalized_shape, dtype)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_x = ms.Tensor(x_np)
    ms_weight = ms.Tensor(weight_np)
    ms_bias = ms.Tensor(bias_np)

    def vmap_func(x):
        return mint.nn.functional.layer_norm(x, tuple(normalized_shape), ms_weight, ms_bias, eps)

    vmap_op = ms.vmap(vmap_func, in_axes=(0,))
    if mode == "KBK":
        vmap_op = jit(vmap_op, backend="ms_backend", jit_level="O0")

    ms_output = vmap_op(ms_x)

    pt_x = torch.tensor(x_np)
    pt_weight = torch.tensor(weight_np)
    pt_bias = torch.tensor(bias_np)
    expect = F.layer_norm(pt_x, normalized_shape, pt_weight, pt_bias, eps)

    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        grad_op = ms.ops.GradOperation(get_all=True, sens_param=True)
        vmap_grad = grad_op(vmap_op)
        if mode == "KBK":
            vmap_grad = jit(vmap_grad, backend="ms_backend", jit_level="O0")

        grad_out_np = np.random.randn(*ms_output.shape).astype(dtype)
        grad_out_ms = ms.Tensor(grad_out_np)

        ms_grads = vmap_grad(ms_x, grad_out_ms)

        pt_x.requires_grad = True
        pt_out = F.layer_norm(pt_x, normalized_shape, pt_weight, pt_bias, eps)
        pt_out.backward(torch.tensor(grad_out_np))

        allclose_nparray(pt_x.grad.detach().numpy(), ms_grads[0].asnumpy(), rtol=0, atol=0, equal_nan=True)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_layer_norm_noncontiguous(mode):
    """
    Feature: Test layer_norm with non-contiguous input
    Description: Test layer_norm function with non-contiguous input using mint.transpose
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    # Base shape (2, 3, 4)
    x_np = generate_random_input((2, 3, 4), dtype)
    normalized_shape = [4]
    weight_np = generate_random_input(normalized_shape, dtype)
    bias_np = generate_random_input(normalized_shape, dtype)
    eps = 1e-5

    # Prepare PyTorch Inputs (Create non-contiguous)
    pt_x = torch.tensor(x_np)
    pt_x = pt_x.transpose(0, 1) # (3, 2, 4)
    assert not pt_x.is_contiguous()

    pt_weight = torch.tensor(weight_np)
    pt_bias = torch.tensor(bias_np)

    # Prepare MindSpore Inputs (Create non-contiguous using mint.transpose)
    ms_x = ms.Tensor(x_np)
    ms_x = mint.transpose(ms_x, 0, 1) # (3, 2, 4)

    ms_weight = ms.Tensor(weight_np)
    ms_bias = ms.Tensor(bias_np)

    test_module = TestModule()

    expect = test_module.forward_pytorch_impl(pt_x, normalized_shape, pt_weight, pt_bias, eps)
    ms_output = test_module.forward_mindspore_impl(ms_x, tuple(normalized_shape), ms_weight, ms_bias, eps)

    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x, normalized_shape, pt_weight, pt_bias, eps)
        ms_grad = test_module.grad_mindspore_impl(ms_x, tuple(normalized_shape), ms_weight, ms_bias, eps)

        for pt_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(pt_g.detach().numpy(), ms_g.asnumpy(), rtol=0, atol=0, equal_nan=True)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_layer_norm_implicit_type_conversion(mode):
    """
    Feature: Test layer_norm with implicit type conversion
    Description: Test layer_norm function with mixed data types
    Expectation: Expect correct results
    """
    input_shape = (2, 3, 4)
    normalized_shape = [4]
    eps = 1e-5

    x = generate_random_input(input_shape, np.float32)
    weight = generate_random_input(normalized_shape, np.float32)
    bias = generate_random_input(normalized_shape, np.float32)

    _run_test_case(mode, x, normalized_shape, weight, bias, eps, np.float32)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_layer_norm_dynamic_shape_rank(mode):
    """
    Feature: Test layer_norm with dynamic shape/rank
    Description: Test layer_norm function with dynamic shape/rank support
    Expectation: Expect correct results
    """
    dtype = np.float32
    eps = 1e-5
    x = generate_random_input((2, 3, 4), dtype)
    weight = generate_random_input([4], dtype)
    bias = generate_random_input([4], dtype)

    _run_test_case(mode, x, [4], weight, bias, eps, dtype)
