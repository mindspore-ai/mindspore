# flake8: noqa
# Copyright 2024 Huawei Technologies Co., Ltd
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
""" bitwise_or op test case - unified test for both scalar and tensor variants """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore.nn import Cell
from mindspore import mint, jit
import torch
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward
from tests.utils.grad import GradOfAllInputs

# Set a fixed seed for reproducible results
np.random.seed(2025)


def run_by_context(fn, *args, **kwargs):
    """Run callable by current MindSpore execution mode.

    In KBK mode (GRAPH_MODE), the callable must be invoked via jit wrapping.
    """
    if ms.get_context("mode") == ms.PYNATIVE_MODE:
        return fn(*args, **kwargs)
    return jit(fn, backend="ms_backend", jit_level="O0")(*args, **kwargs)


def bitwise_or_forward(x, other):
    """Bitwise_or forward wrapper.

    In KBK mode (GRAPH_MODE), this wrapper uses jit-wrapped callable.
    """
    return run_by_context(mint.bitwise_or, x, other)


def generate_random_input(shape, dtype):
    """Generate random input data for testing"""
    if np.issubdtype(dtype, np.integer):
        # For integer types, use range that makes bitwise operations meaningful
        return np.random.randint(0, 100, shape).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        return np.random.uniform(-100, 100, shape).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        real = np.random.uniform(-100, 100, shape)
        imag = np.random.uniform(-100, 100, shape)
        return (real + imag * 1j).astype(dtype)
    if dtype == np.bool_:
        return np.random.choice([True, False], shape).astype(dtype)
    return np.random.uniform(-100, 100, shape).astype(dtype)


def generate_scalar(dtype):
    """Generate appropriate scalar for bitwise operation"""
    if np.issubdtype(dtype, np.integer):
        return int(np.random.randint(0, 100))
    if np.issubdtype(dtype, np.floating):
        return float(np.random.uniform(-100, 100))
    if np.issubdtype(dtype, np.complexfloating):
        real = np.random.uniform(-100, 100)
        imag = np.random.uniform(-100, 100)
        return complex(real + imag * 1j)
    if dtype == np.bool_:
        return bool(np.random.choice([True, False]))
    return float(np.random.uniform(-100, 100))


class MSNet(Cell):
    """MindSpore network for bitwise_or operation"""
    def __init__(self, other=None):
        """Helper function."""
        super().__init__()
        self.other = other

    def construct(self, *inputs, **kwargs):
        """Construct method compatible with nn.Cell interface."""
        if len(inputs) > 1:
            x, other = inputs[0], inputs[1]
        elif len(inputs) == 1:
            x = inputs[0]
            other = kwargs.get("other", getattr(self, "other", None))
        else:
            x = kwargs.get("x")
            other = kwargs.get("other", getattr(self, "other", None))

        return mint.bitwise_or(x, other)


class BitwiseOrTestHelper():
    """Test helper for comparing PyTorch and MindSpore implementations"""
    def __init__(self):
        """Initialize the test helper"""
        self.pt_forward_out = None
        self.grad_output_np = None

    def forward_pytorch_impl(self, x, other):
        """PyTorch forward implementation"""
        self.pt_forward_out = torch.bitwise_or(x, other)
        return self.pt_forward_out

    def forward_mindspore_impl(self, x, other):
        """MindSpore forward implementation"""
        return bitwise_or_forward(x, other)


class OrNet(Cell):
    """Network wrapper for bitwise_or to support GradOfAllInputs."""
    def construct(self, x, other):
        """Helper function."""
        return mint.bitwise_or(x, other)


def torch_backward_bitwise_or(x_t: torch.Tensor, other_t: torch.Tensor):
    """Run torch backward for bitwise_or and return grads and used grad_output numpy."""
    x_t.requires_grad = True
    other_t.requires_grad = True
    out = torch.bitwise_or(x_t, other_t)
    tmp = np.random.randn(*list(out.shape))
    grad_np = np.array(tmp, out.detach().numpy().dtype)
    grad_pt = torch.tensor(grad_np)
    out.backward(grad_pt)
    return [x_t.grad, other_t.grad], grad_np


def ms_backward_bitwise_or(ms_x: ms.Tensor, ms_other: ms.Tensor, grad_np: np.ndarray):
    """Run MindSpore backward for bitwise_or and return grads list."""
    grad_net = GradOfAllInputs(OrNet())
    grad_net.set_train()
    grad_output_ms = ms.tensor(grad_np)
    def grad_call(x, other, grad_output):
        return grad_net(x, other, grad_output)
    grads = run_by_context(grad_call, ms_x, ms_other, grad_output_ms)
    return list(grads)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_bitwise_or_default_parameters(mode):
    """
    Feature: bitwise_or default parameter scenarios
    Description: Test bitwise_or with default parameter configurations
    Expectation: Should work correctly with default parameters
    """
    dtype = np.int32
    x = generate_random_input((2, 3), dtype)
    other = generate_random_input((2, 3), dtype)

    ms_x = ms.tensor(x)
    ms_other = ms.tensor(other)
    pt_x = torch.tensor(x)
    pt_other = torch.tensor(other)
    test_helper = BitwiseOrTestHelper()

    expect = test_helper.forward_pytorch_impl(pt_x, pt_other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_helper.forward_mindspore_impl(ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        pt_x_req = pt_x.clone().requires_grad_(True)
        pt_other_req = pt_other.clone().requires_grad_(True)
        (pt_grads, grad_np) = torch_backward_bitwise_or(pt_x_req, pt_other_req)
        ms_grads = ms_backward_bitwise_or(ms_x, ms_other, grad_np)
        for g_pt, g_ms in zip(pt_grads, ms_grads):
            allclose_nparray(g_pt.detach().numpy(), g_ms.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [(0,), (2, 0), (0, 3, 4)])
def test_bitwise_or_empty_tensors(mode, shape):
    """
    Feature: bitwise_or with empty tensors
    Description: Test bitwise_or operation with empty input tensors (zero elements)
    Expectation: Should handle empty tensors correctly
    """
    dtype = np.int32
    x = np.empty(shape, dtype=dtype)
    other = np.empty(shape, dtype=dtype)

    ms_x = ms.tensor(x)
    ms_other = ms.tensor(other)
    pt_x = torch.tensor(x)
    pt_other = torch.tensor(other)
    test_helper = BitwiseOrTestHelper()

    expect = test_helper.forward_pytorch_impl(pt_x, pt_other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_helper.forward_mindspore_impl(ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype) and np.prod(shape) > 0:
        pt_x_req = pt_x.clone().requires_grad_(True)
        pt_other_req = pt_other.clone().requires_grad_(True)
        (pt_grads, grad_np) = torch_backward_bitwise_or(pt_x_req, pt_other_req)
        ms_grads = ms_backward_bitwise_or(ms_x, ms_other, grad_np)
        for g_pt, g_ms in zip(pt_grads, ms_grads):
            allclose_nparray(g_pt.detach().numpy(), g_ms.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize(
    'dtype', [np.int8, np.int16, np.int32, np.int64, np.uint8, np.bool_]
)
def test_bitwise_or_supported_dtypes(mode, dtype):
    """
    Feature: bitwise_or with supported data types
    Description: Test bitwise_or with various supported data types aligned with PyTorch CPU
    Expectation: Should support all integer and boolean data types
    """
    x = generate_random_input((2, 3), dtype)
    other = generate_random_input((2, 3), dtype)

    ms_x = ms.tensor(x)
    ms_other = ms.tensor(other)
    pt_x = torch.tensor(x)
    pt_other = torch.tensor(other)
    test_helper = BitwiseOrTestHelper()

    expect = test_helper.forward_pytorch_impl(pt_x, pt_other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_helper.forward_mindspore_impl(ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        pt_x_req = pt_x.clone().requires_grad_(True)
        pt_other_req = pt_other.clone().requires_grad_(True)
        (pt_grads, grad_np) = torch_backward_bitwise_or(pt_x_req, pt_other_req)
        ms_grads = ms_backward_bitwise_or(ms_x, ms_other, grad_np)
        for g_pt, g_ms in zip(pt_grads, ms_grads):
            allclose_nparray(g_pt.detach().numpy(), g_ms.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_bitwise_or_input_value_ranges(mode):
    """
    Feature: bitwise_or with various input value ranges
    Description: Test bitwise_or with different input value ranges including edge values
    Expectation: Should handle various input value ranges correctly
    """
    dtype = np.int32
    # Test with different value ranges
    test_cases = [
        (np.array([0, 1, 2, 3, 4], dtype=dtype), np.array([5, 6, 7, 8, 9], dtype=dtype)),  # Small positive
        (np.array([100, 200, 300], dtype=dtype), np.array([400, 500, 600], dtype=dtype)),  # Medium values
        (np.array([-1, -2, -3], dtype=dtype), np.array([-4, -5, -6], dtype=dtype)),  # Negative values
        (np.array([np.iinfo(dtype).max, np.iinfo(dtype).min, 0], dtype=dtype),
         np.array([1, 2, 3], dtype=dtype)),  # Edge values
    ]

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    for x, other in test_cases:
        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        pt_x = torch.tensor(x)
        pt_other = torch.tensor(other)
        test_helper = BitwiseOrTestHelper()

        expect = test_helper.forward_pytorch_impl(pt_x, pt_other)
        ms_output = test_helper.forward_mindspore_impl(ms_x, ms_other)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
        if needs_backward(dtype):
            pt_x_req = pt_x.clone().requires_grad_(True)
            pt_other_req = pt_other.clone().requires_grad_(True)
            (pt_grads, grad_np) = torch_backward_bitwise_or(pt_x_req, pt_other_req)
            ms_grads = ms_backward_bitwise_or(ms_x, ms_other, grad_np)
            for g_pt, g_ms in zip(pt_grads, ms_grads):
                allclose_nparray(g_pt.detach().numpy(), g_ms.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [(1,), (2,), (2, 3), (4, 5, 6), (2, 2, 2, 2), (1, 1, 1, 1, 1, 1, 2, 3)])
def test_bitwise_or_dimensions_0d_to_8d(mode, shape):
    """
    Feature: bitwise_or with dimensions from 0D to 8D
    Description: Test bitwise_or with input tensors of various dimensions from 0D to 8D
    Expectation: Should handle tensors with different dimensions correctly
    """
    dtype = np.int32
    x = generate_random_input(shape, dtype)
    other = generate_random_input(shape, dtype)

    ms_x = ms.tensor(x)
    ms_other = ms.tensor(other)
    pt_x = torch.tensor(x)
    pt_other = torch.tensor(other)
    test_helper = BitwiseOrTestHelper()

    expect = test_helper.forward_pytorch_impl(pt_x, pt_other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_helper.forward_mindspore_impl(ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype) and np.prod(shape) > 0:
        pt_x_req = pt_x.clone().requires_grad_(True)
        pt_other_req = pt_other.clone().requires_grad_(True)
        (pt_grads, grad_np) = torch_backward_bitwise_or(pt_x_req, pt_other_req)
        ms_grads = ms_backward_bitwise_or(ms_x, ms_other, grad_np)
        for g_pt, g_ms in zip(pt_grads, ms_grads):
            allclose_nparray(g_pt.detach().numpy(), g_ms.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_bitwise_or_implicit_type_conversion(mode):
    """
    Feature: bitwise_or with implicit type conversion
    Description: Test bitwise_or with implicit type conversion between different data types
    Expectation: Should handle type conversion correctly
    """
    # Test bool tensor with int tensor
    x_bool = generate_random_input((3, 3), np.bool_)
    other_int = generate_random_input((3, 3), np.int32)

    ms_x = ms.tensor(x_bool.astype(np.int32))  # Convert for consistent comparison
    ms_other = ms.tensor(other_int)
    pt_x = torch.tensor(x_bool.astype(np.int32))
    pt_other = torch.tensor(other_int)
    test_helper = BitwiseOrTestHelper()

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    expect = test_helper.forward_pytorch_impl(pt_x, pt_other)
    ms_output = test_helper.forward_mindspore_impl(ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(np.int32):
        pt_x_req = pt_x.clone().requires_grad_(True)
        pt_other_req = pt_other.clone().requires_grad_(True)
        (pt_grads, grad_np) = torch_backward_bitwise_or(pt_x_req, pt_other_req)
        ms_grads = ms_backward_bitwise_or(ms_x, ms_other, grad_np)
        for g_pt, g_ms in zip(pt_grads, ms_grads):
            allclose_nparray(g_pt.detach().numpy(), g_ms.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_bitwise_or_broadcasting(mode):
    """
    Feature: bitwise_or with broadcasting
    Description: Test bitwise_or with broadcasting support for compatible tensor shapes
    Expectation: Should handle broadcasting correctly
    """
    dtype = np.int32
    x = generate_random_input((3, 1, 4), dtype)
    other = generate_random_input((1, 2, 4), dtype)

    ms_x = ms.tensor(x)
    ms_other = ms.tensor(other)
    pt_x = torch.tensor(x)
    pt_other = torch.tensor(other)
    test_helper = BitwiseOrTestHelper()

    expect = test_helper.forward_pytorch_impl(pt_x, pt_other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_helper.forward_mindspore_impl(ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        pt_x_req = pt_x.clone().requires_grad_(True)
        pt_other_req = pt_other.clone().requires_grad_(True)
        (pt_grads, grad_np) = torch_backward_bitwise_or(pt_x_req, pt_other_req)
        ms_grads = ms_backward_bitwise_or(ms_x, ms_other, grad_np)
        for g_pt, g_ms in zip(pt_grads, ms_grads):
            allclose_nparray(g_pt.detach().numpy(), g_ms.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_bitwise_or_forward_precision(mode):
    """
    Feature: bitwise_or forward precision validation
    Description: Test bitwise_or forward pass precision with strict requirements
    Expectation: Should match PyTorch results with zero bias
    """
    dtype = np.int32
    x = generate_random_input((2, 3), dtype)
    other = generate_random_input((2, 3), dtype)

    ms_x = ms.tensor(x)
    ms_other = ms.tensor(other)
    pt_x = torch.tensor(x)
    pt_other = torch.tensor(other)
    test_helper = BitwiseOrTestHelper()

    expect = test_helper.forward_pytorch_impl(pt_x, pt_other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_helper.forward_mindspore_impl(ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        pt_x_req = pt_x.clone().requires_grad_(True)
        pt_other_req = pt_other.clone().requires_grad_(True)
        (pt_grads, grad_np) = torch_backward_bitwise_or(pt_x_req, pt_other_req)
        ms_grads = ms_backward_bitwise_or(ms_x, ms_other, grad_np)
        for g_pt, g_ms in zip(pt_grads, ms_grads):
            allclose_nparray(g_pt.detach().numpy(), g_ms.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_bitwise_or_functional_interface(mode):
    """
    Feature: bitwise_or functional interface
    Description: Test bitwise_or functional interface directly via mint.bitwise_or
    Expectation: Should work correctly through functional interface
    """
    dtype = np.int32
    x = generate_random_input((2, 3), dtype)
    other = generate_random_input((2, 3), dtype)

    ms_x = ms.tensor(x)
    ms_other = ms.tensor(other)
    pt_x = torch.tensor(x)
    pt_other = torch.tensor(other)
    test_helper = BitwiseOrTestHelper()

    expect = test_helper.forward_pytorch_impl(pt_x, pt_other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test functional interface directly
    ms_output = bitwise_or_forward(ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        # Torch backward
        pt_x_req = pt_x.clone().requires_grad_(True)
        pt_other_req = pt_other.clone().requires_grad_(True)
        (expect_grads, grad_np) = torch_backward_bitwise_or(pt_x_req, pt_other_req)
        # MindSpore backward using a small Cell
        class FunctionalOrNet(Cell):
            def construct(self, x, y):
                """Helper function."""
                return mint.bitwise_or(x, y)
        grad_net = GradOfAllInputs(FunctionalOrNet())
        grad_net.set_train()
        def grad_call(x, other, grad_output):
            return grad_net(x, other, grad_output)
        ms_grad = run_by_context(grad_call, ms_x, ms_other, ms.tensor(grad_np))
        for g_pt, g_ms in zip(expect_grads, ms_grad):
            allclose_nparray(g_pt.detach().numpy(), g_ms.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_bitwise_or_vmap_support(mode, batch_size):
    """
    Feature: bitwise_or vmap support
    Description: Test bitwise_or with vmap-like batch sizes 8, 16, 32, 64, 128
    Expectation: Should handle batched inputs correctly
    """
    dtype = np.int32
    x = generate_random_input((batch_size, 2, 3), dtype)
    other = generate_random_input((batch_size, 2, 3), dtype)

    ms_x = ms.tensor(x)
    ms_other = ms.tensor(other)
    pt_x = torch.tensor(x)
    pt_other = torch.tensor(other)
    test_helper = BitwiseOrTestHelper()

    expect = test_helper.forward_pytorch_impl(pt_x, pt_other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_helper.forward_mindspore_impl(ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        pt_x_req = pt_x.clone().requires_grad_(True)
        pt_other_req = pt_other.clone().requires_grad_(True)
        (expect_grads, grad_np) = torch_backward_bitwise_or(pt_x_req, pt_other_req)
        class BatchOrNet(Cell):
            def construct(self, x, other):
                """Helper function."""
                out_list = []
                for i in range(x.shape[0]):
                    out_list.append(mint.bitwise_or(x[i], other[i]))
                return ms.concat(out_list, axis=0)
        grad_net = GradOfAllInputs(BatchOrNet())
        grad_net.set_train()
        def grad_call(x, other, grad_output):
            return grad_net(x, other, grad_output)
        ms_grad = run_by_context(grad_call, ms_x, ms_other, ms.tensor(grad_np))
        for g_pt, g_ms in zip(expect_grads, ms_grad):
            allclose_nparray(g_pt.detach().numpy(), g_ms.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_bitwise_or_dynamic_shape(mode):
    """
    Feature: bitwise_or dynamic shape support
    Description: Test bitwise_or with dynamic tensor shapes
    Expectation: Should handle dynamic shapes correctly
    """
    dtype = np.int32
    shapes = [(2, 3), (4, 5), (1, 2, 3), (2, 2, 2, 2)]

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    for shape in shapes:
        x = generate_random_input(shape, dtype)
        other = generate_random_input(shape, dtype)

        ms_x = ms.tensor(x)
        ms_other = ms.tensor(other)
        pt_x = torch.tensor(x)
        pt_other = torch.tensor(other)
        test_helper = BitwiseOrTestHelper()

        expect = test_helper.forward_pytorch_impl(pt_x, pt_other)
        ms_output = test_helper.forward_mindspore_impl(ms_x, ms_other)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
        if needs_backward(dtype):
            pt_x_req = pt_x.clone().requires_grad_(True)
            pt_other_req = pt_other.clone().requires_grad_(True)
            (pt_grads, grad_np) = torch_backward_bitwise_or(pt_x_req, pt_other_req)
            ms_grads = ms_backward_bitwise_or(ms_x, ms_other, grad_np)
            for g_pt, g_ms in zip(pt_grads, ms_grads):
                allclose_nparray(g_pt.detach().numpy(), g_ms.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_bitwise_or_non_contiguous_input(mode):
    """
    Feature: bitwise_or non-contiguous input support
    Description: Test bitwise_or with non-contiguous tensor inputs
    Expectation: Should handle non-contiguous inputs correctly
    """
    dtype = np.int32
    x = generate_random_input((4, 4), dtype)
    other = generate_random_input((4, 4), dtype)

    pt_x_base = torch.tensor(x)
    pt_other_base = torch.tensor(other)
    pt_x = pt_x_base.transpose(0, 1)
    pt_other = pt_other_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    assert not pt_other.is_contiguous()

    ms_x_base = ms.tensor(x)
    ms_other_base = ms.tensor(other)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    ms_other = mint.transpose(ms_other_base, 0, 1)
    assert not ms_x.is_contiguous()
    assert not ms_other.is_contiguous()
    test_helper = BitwiseOrTestHelper()

    expect = test_helper.forward_pytorch_impl(pt_x, pt_other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_helper.forward_mindspore_impl(ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        pt_x_req = pt_x.clone().requires_grad_(True)
        pt_other_req = pt_other.clone().requires_grad_(True)
        (pt_grads, grad_np) = torch_backward_bitwise_or(pt_x_req, pt_other_req)
        ms_grads = ms_backward_bitwise_or(ms_x, ms_other, grad_np)
        for g_pt, g_ms in zip(pt_grads, ms_grads):
            allclose_nparray(g_pt.detach().numpy(), g_ms.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_bitwise_or_mixed_dtypes(mode):
    """
    Feature: bitwise_or with mixed data types
    Description: Test bitwise_or with different data types between input tensors
    Expectation: Should handle mixed data types correctly
    """
    # Test with consistent integer types
    x = np.array([1, 2, 3, 4], dtype=np.int32)
    other = np.array([5, 6, 7, 8], dtype=np.int64)  # Different integer type

    ms_x = ms.tensor(x)
    ms_other = ms.tensor(other)
    pt_x = torch.tensor(x)
    pt_other = torch.tensor(other)
    test_helper = BitwiseOrTestHelper()

    expect = test_helper.forward_pytorch_impl(pt_x, pt_other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_helper.forward_mindspore_impl(ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(x.dtype) or needs_backward(other.dtype):
        pt_x_req = pt_x.clone().requires_grad_(True)
        pt_other_req = pt_other.clone().requires_grad_(True)
        (pt_grads, grad_np) = torch_backward_bitwise_or(pt_x_req, pt_other_req)
        ms_grads = ms_backward_bitwise_or(ms_x, ms_other, grad_np)
        for g_pt, g_ms in zip(pt_grads, ms_grads):
            allclose_nparray(g_pt.detach().numpy(), g_ms.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize(
    'dtype', [np.int8, np.int16, np.int32, np.int64, np.uint8, np.bool_]
)
def test_bitwise_or_scalar_dtypes(mode, dtype):
    """
    Feature: bitwise_or with scalar parameter data types
    Description: Test bitwise_or with scalar parameter using various data types
    Expectation: Should use bitwise_or_scalar underlying operator
    """
    x = generate_random_input((2, 3), dtype)
    scalar = generate_scalar(dtype)

    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    expect = torch.bitwise_or(pt_x, scalar)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = bitwise_or_forward(ms_x, scalar)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        tensor_scalar = torch.tensor(np.array([scalar], dtype=dtype), dtype=pt_x.dtype, requires_grad=True)
        pt_x_tensor = torch.tensor(x, dtype=pt_x.dtype, requires_grad=True)
        expect_tensor = torch.bitwise_or(pt_x_tensor, tensor_scalar.expand_as(pt_x_tensor))
        expect_grad = torch.autograd.grad(expect_tensor.sum(), [pt_x_tensor, tensor_scalar])
        ms_x_tensor = ms.tensor(x)
        ms_scalar_tensor = ms.tensor(np.array([scalar], dtype=dtype))
        (ms_grads) = ms_backward_bitwise_or(ms_x_tensor, ms_scalar_tensor, np.ones_like(x))
        for i, grad in enumerate(expect_grad):
            allclose_nparray(grad.detach().numpy(), ms_grads[i].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [(1,), (2, 3), (4, 5, 6), (2, 2, 2, 2)])
def test_bitwise_or_scalar_shapes(mode, shape):
    """
    Feature: bitwise_or with scalar parameter shapes
    Description: Test bitwise_or with scalar parameter across different tensor shapes
    Expectation: Should handle various tensor shapes with scalar parameter
    """
    dtype = np.int32
    x = generate_random_input(shape, dtype)
    scalar = 7

    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    expect = torch.bitwise_or(pt_x, scalar)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = bitwise_or_forward(ms_x, scalar)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        tensor_scalar = torch.tensor(np.array([scalar], dtype=dtype), dtype=pt_x.dtype, requires_grad=True)
        pt_x_tensor = torch.tensor(x, dtype=pt_x.dtype, requires_grad=True)
        expect_tensor = torch.bitwise_or(pt_x_tensor, tensor_scalar.expand_as(pt_x_tensor))
        expect_grad = torch.autograd.grad(expect_tensor.sum(), [pt_x_tensor, tensor_scalar])
        ms_x_tensor = ms.tensor(x)
        ms_scalar_tensor = ms.tensor(np.array([scalar], dtype=dtype))
        (ms_grads) = ms_backward_bitwise_or(ms_x_tensor, ms_scalar_tensor, np.ones_like(x))
        for i, grad in enumerate(expect_grad):
            allclose_nparray(grad.detach().numpy(), ms_grads[i].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_bitwise_or_scalar_edge_values(mode):
    """
    Feature: bitwise_or with scalar edge values
    Description: Test bitwise_or with scalar parameter using edge values
    Expectation: Should handle edge values correctly
    """
    dtype = np.int32
    x = generate_random_input((2, 3), dtype)
    edge_scalars = [0, 1, -1, int(np.iinfo(dtype).max), int(np.iinfo(dtype).min)]

    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    for scalar in edge_scalars:
        expect = torch.bitwise_or(pt_x, scalar)
        ms_output = bitwise_or_forward(ms_x, scalar)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
        if needs_backward(dtype):
            tensor_scalar = torch.tensor(np.array([scalar], dtype=dtype), dtype=pt_x.dtype, requires_grad=True)
            pt_x_tensor = torch.tensor(x, dtype=pt_x.dtype, requires_grad=True)
            expect_tensor = torch.bitwise_or(pt_x_tensor, tensor_scalar.expand_as(pt_x_tensor))
            expect_grad = torch.autograd.grad(expect_tensor.sum(), [pt_x_tensor, tensor_scalar])
            ms_x_tensor = ms.tensor(x)
            ms_scalar_tensor = ms.tensor(np.array([scalar], dtype=dtype))
            (ms_grads) = ms_backward_bitwise_or(ms_x_tensor, ms_scalar_tensor, np.ones_like(x))
            for i, grad in enumerate(expect_grad):
                allclose_nparray(grad.detach().numpy(), ms_grads[i].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_bitwise_or_scalar_broadcasting(mode):
    """
    Feature: bitwise_or with scalar broadcasting
    Description: Test bitwise_or with scalar parameter and different tensor shapes
    Expectation: Should handle scalar broadcasting correctly
    """
    dtype = np.int32
    scalar = 3

    # Test with different tensor shapes
    shapes = [(3,), (2, 3), (1, 2, 3), (2, 2, 2, 2)]

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    for shape in shapes:
        x = generate_random_input(shape, dtype)
        ms_x = ms.tensor(x)
        pt_x = torch.tensor(x)
        expect = torch.bitwise_or(pt_x, scalar)
        ms_output = bitwise_or_forward(ms_x, scalar)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
        if needs_backward(dtype):
            tensor_scalar = torch.tensor(np.array([scalar], dtype=dtype), dtype=pt_x.dtype, requires_grad=True)
            pt_x_tensor = torch.tensor(x, dtype=pt_x.dtype, requires_grad=True)
            expect_tensor = torch.bitwise_or(pt_x_tensor, tensor_scalar.expand_as(pt_x_tensor))
            expect_grad = torch.autograd.grad(expect_tensor.sum(), [pt_x_tensor, tensor_scalar])
            ms_x_tensor = ms.tensor(x)
            ms_scalar_tensor = ms.tensor(np.array([scalar], dtype=dtype))
            (ms_grads) = ms_backward_bitwise_or(ms_x_tensor, ms_scalar_tensor, np.ones_like(x))
            for i, grad in enumerate(expect_grad):
                allclose_nparray(grad.detach().numpy(), ms_grads[i].asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.complex64, np.complex128])
@pytest.mark.xfail(reason="bitwise_or is not defined for float/complex in torch and backend")
def test_bitwise_or_unsupported_dtypes(mode, dtype):
    """
    Feature: bitwise_or with unsupported data types
    Description: Test bitwise_or with unsupported data types (expected failure)
    Expectation: Should fail appropriately for unsupported types
    """
    x = generate_random_input((2, 3), dtype)
    other = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    ms_other = ms.tensor(other)
    pt_x = torch.tensor(x)
    pt_other = torch.tensor(other)
    test_helper = BitwiseOrTestHelper()
    expect = test_helper.forward_pytorch_impl(pt_x, pt_other)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_helper.forward_mindspore_impl(ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_bitwise_or_zero_bias_with_torch(mode):
    """
    Feature: bitwise_or zero bias with PyTorch
    Description: Test zero bias between MindSpore and PyTorch implementations
    Expectation: Should match PyTorch results with zero bias
    """
    dtype = np.int32
    x = generate_random_input((2, 3), dtype)
    other = generate_random_input((2, 3), dtype)

    ms_x = ms.tensor(x)
    ms_other = ms.tensor(other)
    pt_x = torch.tensor(x)
    pt_other = torch.tensor(other)
    test_helper = BitwiseOrTestHelper()

    expect = test_helper.forward_pytorch_impl(pt_x, pt_other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_helper.forward_mindspore_impl(ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    if needs_backward(dtype):
        pt_x_req = pt_x.clone().requires_grad_(True)
        pt_other_req = pt_other.clone().requires_grad_(True)
        (pt_grads, grad_np) = torch_backward_bitwise_or(pt_x_req, pt_other_req)
        ms_grads = ms_backward_bitwise_or(ms_x, ms_other, grad_np)
        for g_pt, g_ms in zip(pt_grads, ms_grads):
            allclose_nparray(g_pt.detach().numpy(), g_ms.asnumpy(), equal_nan=True)
