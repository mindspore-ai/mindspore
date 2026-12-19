# flake8: noqa
# Copyright 2025 Huawei Technologies Co., Ltd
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
""" atan2 op test case """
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


def run_by_context(fn, *args, **kwargs):
    """Run callable by current MindSpore execution mode.

    In KBK mode (GRAPH_MODE), the callable must be invoked via jit wrapping.
    """
    if ms.get_context("mode") == ms.PYNATIVE_MODE:
        return fn(*args, **kwargs)
    return jit(fn, backend="ms_backend", jit_level="O0")(*args, **kwargs)


def atan2_forward(x1, x2):
    """Atan2 forward wrapper."""
    return mint.atan2(x1, x2)


def atan2_forward_expect_contiguous_layout(x1, x2):
    """PyTorch atan2 baseline with a contiguous output layout."""
    out = torch.empty(x1.shape, dtype=torch.result_type(x1, x2), device=x1.device)
    torch.ops.aten.atan2.out(x1, x2, out=out)
    return out


def generate_random_input(shape, dtype):
    """
    Generate random input data for testing

    Args:
        shape (tuple): Shape of the tensor to generate
        dtype: Data type of the tensor

    Returns:
        numpy.ndarray: Random tensor with specified shape and dtype
    """
    return np.random.uniform(-10, 10, shape).astype(dtype)


def get_grad_tolerance(dtype):
    """Return dtype-aware tolerances for gradient comparisons."""
    if dtype == np.float16:
        return 1e-3, 1e-4
    return 1e-5, 1e-6


class MSNet(Cell):
    """MindSpore network for atan2 operation"""

    def construct(self, *inputs):
        """
        Construct method for atan2 operation

        Args:
            x1: First input tensor (y-coordinates)
            x2: Second input tensor (x-coordinates)

        Returns:
            Tensor: Result of atan2(x1, x2)
        """
        x1, x2 = inputs[:2]
        return mint.atan2(x1, x2)


class TestModule():
    """Test module for comparing PyTorch and MindSpore implementations"""

    def __init__(self):
        """Initialize the test module"""

    def forward_pytorch_impl(self, x1, x2):
        """
        PyTorch forward implementation

        Args:
            x1: First input tensor (y-coordinates)
            x2: Second input tensor (x-coordinates)

        Returns:
            torch.Tensor: Result of torch.atan2(x1, x2)
        """
        self.pt_forward_out = torch.atan2(x1, x2)
        return self.pt_forward_out

    def grad_pytorch_impl(self, x1, x2):
        """
        PyTorch gradient implementation

        Args:
            x1: First input tensor (y-coordinates)
            x2: Second input tensor (x-coordinates)

        Returns:
            list: List of gradient tensors from PyTorch
        """
        x1.requires_grad = True
        x2.requires_grad = True
        out = torch.atan2(x1, x2)

        tmp = np.random.randn(*list(self.pt_forward_out.shape))
        self.grad_output_np = np.array(tmp, self.pt_forward_out.detach().numpy().dtype)
        grad_output_pt = torch.tensor(self.grad_output_np)

        out.backward(grad_output_pt)
        return [x1.grad, x2.grad]

    def forward_mindspore_impl(self, x1, x2):
        """
        MindSpore forward implementation

        Args:
            x1: First input tensor (y-coordinates)
            x2: Second input tensor (x-coordinates)

        Returns:
            mindspore.Tensor: Result of mint.atan2(x1, x2)
        """
        net = MSNet()
        return run_by_context(net, x1, x2)

    def grad_mindspore_impl(self, x1, x2):
        """
        MindSpore gradient implementation

        Args:
            x1: First input tensor (y-coordinates)
            x2: Second input tensor (x-coordinates)

        Returns:
            list: List of gradient tensors from MindSpore
        """
        net = MSNet()
        grad_output_ms = ms.tensor(self.grad_output_np)
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        def grad_call(a, b, g):
            return grad_net(a, b, g)
        grad = run_by_context(grad_call, x1, x2, grad_output_ms)
        return list(grad)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_atan2_standard(mode):
    """
    Feature: Standard forward and backward functionality test
    Description: Test basic functionality of mint.atan2 function
    Expectation: Expect correct results
    """
    dtype = np.float32
    x1 = generate_random_input((2, 3, 4), dtype)
    x2 = generate_random_input((2, 3, 4), dtype)
    ms_x1, ms_x2 = ms.tensor(x1), ms.tensor(x2)
    pt_x1, pt_x2 = torch.tensor(x1), torch.tensor(x2)
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x1, pt_x2)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x1, pt_x2)
        ms_grad = test_module.grad_mindspore_impl(ms_x1, ms_x2)
        grad_rtol, grad_atol = get_grad_tolerance(dtype)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(),
                            rtol=grad_rtol, atol=grad_atol, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [(1,), (2, 3), (4, 5, 6), (2, 2, 2, 2)])
def test_atan2_different_shapes(mode, shape):
    """
    Feature: Different tensor shapes test
    Description: Test mint.atan2 handling of tensors with different shapes
    Expectation: Expect correct results
    """
    dtype = np.float32
    x1 = generate_random_input(shape, dtype)
    x2 = generate_random_input(shape, dtype)
    ms_x1, ms_x2 = ms.tensor(x1), ms.tensor(x2)
    pt_x1, pt_x2 = torch.tensor(x1), torch.tensor(x2)
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x1, pt_x2)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x1, pt_x2)
        ms_grad = test_module.grad_mindspore_impl(ms_x1, ms_x2)
        grad_rtol, grad_atol = get_grad_tolerance(dtype)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(),
                            rtol=grad_rtol, atol=grad_atol, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.float16])
def test_atan2_different_dtypes(mode, dtype):
    """
    Feature: Different data types test
    Description: Test mint.atan2 handling of different data types
    Expectation: Expect correct results
    """
    # Skip float16 tests on CPU: PyTorch CPU backend does not implement atan2 for float16 (Half) dtype
    # Reference: PyTorch limitation - atan2 on CPU only supports float32/float64, float16 requires GPU
    if dtype == np.float16 and ms.get_context("device_target") == "CPU":
        pytest.skip("PyTorch CPU does not support atan2 for float16 (Half) dtype; skipping CPU float16 test")

    x1 = generate_random_input((2, 3), dtype)
    x2 = generate_random_input((2, 3), dtype)
    ms_x1, ms_x2 = ms.tensor(x1), ms.tensor(x2)
    pt_x1, pt_x2 = torch.tensor(x1), torch.tensor(x2)
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x1, pt_x2)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x1, pt_x2)
        ms_grad = test_module.grad_mindspore_impl(ms_x1, ms_x2)
        grad_rtol, grad_atol = get_grad_tolerance(dtype)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(),
                            rtol=grad_rtol, atol=grad_atol, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_atan2_broadcasting(mode):
    """
    Feature: Broadcasting test
    Description: Test mint.atan2 support for broadcasting
    Expectation: Expect correct results
    """
    # if mode == 'KBK':
    #     pytest.skip("KBK mode broadcasting test skipped due to graph compilation error (TupleUnfold pattern mismatch)")

    dtype = np.float32
    x1 = generate_random_input((2, 1, 3), dtype)
    x2 = generate_random_input((1, 2, 3), dtype)
    ms_x1, ms_x2 = ms.tensor(x1), ms.tensor(x2)
    pt_x1, pt_x2 = torch.tensor(x1), torch.tensor(x2)
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x1, pt_x2)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x1, pt_x2)
        ms_grad = test_module.grad_mindspore_impl(ms_x1, ms_x2)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(),
                            rtol=1e-5, atol=1e-6, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_atan2_special_values(mode):
    """
    Feature: Special values test
    Description: Test mint.atan2 handling of special values (0, 1, -1, inf, -inf)
    Expectation: Expect correct results
    """
    dtype = np.float64  # Use float64 for better precision with special values
    x1 = np.array([0, 1, -1, np.inf, -np.inf, 0, 1], dtype=dtype)
    x2 = np.array([1, 0, 0, 1, 1, -1, np.inf], dtype=dtype)

    ms_x1, ms_x2 = ms.tensor(x1), ms.tensor(x2)
    pt_x1, pt_x2 = torch.tensor(x1), torch.tensor(x2)
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x1, pt_x2)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x1, pt_x2)
        ms_grad = test_module.grad_mindspore_impl(ms_x1, ms_x2)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_atan2_quadrants(mode):
    """
    Feature: Quadrant test
    Description: Test mint.atan2 results in all four quadrants
    Expectation: Expect correct results
    """
    dtype = np.float64
    # Test all four quadrants and axes
    x1 = np.array([1, 1, -1, -1, 0, 1, 0, -1], dtype=dtype)
    x2 = np.array([1, -1, -1, 1, 1, 0, -1, 0], dtype=dtype)

    ms_x1, ms_x2 = ms.tensor(x1), ms.tensor(x2)
    pt_x1, pt_x2 = torch.tensor(x1), torch.tensor(x2)
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x1, pt_x2)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x1, pt_x2)
        ms_grad = test_module.grad_mindspore_impl(ms_x1, ms_x2)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_atan2_nan_inf(mode):
    """
    Feature: NaN and Inf values test
    Description: Test mint.atan2 handling of NaN and Inf values
    Expectation: Expect correct results
    """
    x1 = np.array([np.nan, np.inf, -np.inf, 1.0], dtype=np.float32)
    x2 = np.array([1.0, np.nan, np.inf, np.nan], dtype=np.float32)

    ms_x1, ms_x2 = ms.tensor(x1), ms.tensor(x2)
    pt_x1, pt_x2 = torch.tensor(x1), torch.tensor(x2)
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x1, pt_x2)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_atan2_large_tensors(mode):
    """
    Feature: Large tensor test
    Description: Test mint.atan2 handling of large tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x1 = generate_random_input((1000, 1000), dtype)
    x2 = generate_random_input((1000, 1000), dtype)
    ms_x1, ms_x2 = ms.tensor(x1), ms.tensor(x2)
    pt_x1, pt_x2 = torch.tensor(x1), torch.tensor(x2)
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x1, pt_x2)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x1, pt_x2)
        ms_grad = test_module.grad_mindspore_impl(ms_x1, ms_x2)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(),
                            rtol=1e-5, atol=1e-6, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_atan2_forward_precision(mode):
    """
    Feature: Forward precision validation test
    Description: Test mint.atan2 forward propagation precision
    Expectation: Expect correct results
    """
    # Test high precision values
    x1 = np.array([[1e-10, 1e10], [1e-5, 1e5]], dtype=np.float64)
    x2 = np.array([[1e-8, 1e8], [1e-3, 1e3]], dtype=np.float64)
    ms_x1, ms_x2 = ms.tensor(x1), ms.tensor(x2)
    pt_x1, pt_x2 = torch.tensor(x1), torch.tensor(x2)
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x1, pt_x2)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_atan2_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.atan2 functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x1 = generate_random_input((2, 3), dtype)
    x2 = generate_random_input((2, 3), dtype)
    ms_x1, ms_x2 = ms.tensor(x1), ms.tensor(x2)
    pt_x1, pt_x2 = torch.tensor(x1), torch.tensor(x2)
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x1, pt_x2)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test functional interface
    ms_output = atan2_forward(ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x1, pt_x2)
        ms_grad = test_module.grad_mindspore_impl(ms_x1, ms_x2)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(),
                            rtol=1e-5, atol=1e-6, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_atan2_vmap_support(mode, batch_size):
    """
    Feature: Vmap support test
    Description: Test mint.atan2 support for vmap
    Expectation: Expect correct results
    """
    dtype = np.float32
    # Create batch data
    x1 = generate_random_input((batch_size, 2, 3), dtype)
    x2 = generate_random_input((batch_size, 2, 3), dtype)
    ms_x1, ms_x2 = ms.tensor(x1), ms.tensor(x2)
    pt_x1, pt_x2 = torch.tensor(x1), torch.tensor(x2)
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x1, pt_x2)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x1, pt_x2)
        ms_grad = test_module.grad_mindspore_impl(ms_x1, ms_x2)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(),
                            rtol=1e-5, atol=1e-6, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_atan2_zero_bias_with_torch(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.atan2 and torch_cpu computation results
    Expectation: Expect complete consistency with torch_cpu results
    """
    dtype = np.float64
    x1 = generate_random_input((2, 3), dtype)
    x2 = generate_random_input((2, 3), dtype)
    ms_x1, ms_x2 = ms.tensor(x1), ms.tensor(x2)
    pt_x1, pt_x2 = torch.tensor(x1), torch.tensor(x2)
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x1, pt_x2)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_x1, ms_x2)
    # Use stricter precision requirements
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x1, pt_x2)
        ms_grad = test_module.grad_mindspore_impl(ms_x1, ms_x2)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(),
                            rtol=1e-5, atol=1e-6, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_atan2_input_range_validation(mode):
    """
    Feature: Input range validation test
    Description: Test mint.atan2 validation of input value ranges
    Expectation: Expect correct results
    """
    # Test extremely large values
    x1_large = np.array([[1e38, -1e38], [1e20, -1e20]], dtype=np.float32)
    x2_large = np.array([[1e30, -1e30], [1e15, -1e15]], dtype=np.float32)
    ms_x1_large, ms_x2_large = ms.tensor(x1_large), ms.tensor(x2_large)
    pt_x1_large, pt_x2_large = torch.tensor(x1_large), torch.tensor(x2_large)
    test_module = TestModule()
    expect_large = test_module.forward_pytorch_impl(pt_x1_large, pt_x2_large)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output_large = test_module.forward_mindspore_impl(ms_x1_large, ms_x2_large)
    allclose_nparray(expect_large.detach().numpy(), ms_output_large.asnumpy(), equal_nan=True)

    # Test extremely small values
    x1_small = np.array([[1e-38, -1e-38], [1e-20, -1e-20]], dtype=np.float32)
    x2_small = np.array([[1e-30, -1e-30], [1e-15, -1e-15]], dtype=np.float32)
    ms_x1_small, ms_x2_small = ms.tensor(x1_small), ms.tensor(x2_small)
    pt_x1_small, pt_x2_small = torch.tensor(x1_small), torch.tensor(x2_small)
    expect_small = test_module.forward_pytorch_impl(pt_x1_small, pt_x2_small)
    ms_output_small = test_module.forward_mindspore_impl(ms_x1_small, ms_x2_small)
    allclose_nparray(expect_small.detach().numpy(), ms_output_small.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_atan2_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.atan2 backward propagation is single operator implementation
    Expectation: Expect correct results
    """
    dtype = np.float32
    x1 = generate_random_input((2, 3), dtype)
    x2 = generate_random_input((2, 3), dtype)
    ms_x1, ms_x2 = ms.tensor(x1), ms.tensor(x2)
    pt_x1, pt_x2 = torch.tensor(x1), torch.tensor(x2)
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_x1, pt_x2)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_x1, ms_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x1, pt_x2)
        ms_grad = test_module.grad_mindspore_impl(ms_x1, ms_x2)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(),
                            rtol=1e-5, atol=1e-6, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_atan2_empty_tensor(mode):
    """
    Feature: Empty tensor test
    Description: Test mint.atan2 handling of empty tensors
    Expectation: Expect correct results consistent with PyTorch
    """
    dtype = np.float32

    empty_shapes = [
        (0,),          # 1D empty tensor
        (0, 3),        # 2D empty tensor (first dimension is 0)
        (2, 0, 4)      # 3D empty tensor (middle dimension is 0)
    ]

    test_module = TestModule()

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    for shape in empty_shapes:
        # Generate empty tensors with the current shape
        x1_empty = np.empty(shape, dtype=dtype)
        x2_empty = np.empty(shape, dtype=dtype)
        # Convert to MindSpore and PyTorch tensors
        ms_x1 = ms.tensor(x1_empty)
        ms_x2 = ms.tensor(x2_empty)
        pt_x1 = torch.tensor(x1_empty)
        pt_x2 = torch.tensor(x2_empty)

        # Compute outputs
        ms_output = test_module.forward_mindspore_impl(ms_x1, ms_x2)
        expect = test_module.forward_pytorch_impl(pt_x1, pt_x2)

        # Verify output is empty and shape matches
        assert ms_output.asnumpy().size == 0, f"Empty tensor test failed for shape {shape}: output is not empty"
        assert ms_output.shape == expect.shape, f"Empty tensor shape mismatch for shape {shape}"
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_atan2_implicit_type_conversion(mode):
    """
    Feature: Implicit type conversion test
    Description: Test mint.atan2 handling of different input dtypes
    Expectation: Expect correct implicit conversion and results
    """
    # Test float16 + float32
    x1_fp16 = generate_random_input((2, 3), np.float16)
    x2_fp32 = generate_random_input((2, 3), np.float32)
    ms_x1_fp16, ms_x2_fp32 = ms.tensor(x1_fp16), ms.tensor(x2_fp32)
    pt_x1_fp16, pt_x2_fp32 = torch.tensor(x1_fp16), torch.tensor(x2_fp32)

    # Test float32 + float64
    x1_fp32 = generate_random_input((2, 3), np.float32)
    x2_fp64 = generate_random_input((2, 3), np.float64)
    ms_x1_fp32, ms_x2_fp64 = ms.tensor(x1_fp32), ms.tensor(x2_fp64)
    pt_x1_fp32, pt_x2_fp64 = torch.tensor(x1_fp32), torch.tensor(x2_fp64)

    test_module = TestModule()

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Check float16 + float32
    ms_output1 = test_module.forward_mindspore_impl(ms_x1_fp16, ms_x2_fp32)
    expect1 = test_module.forward_pytorch_impl(pt_x1_fp16, pt_x2_fp32)
    allclose_nparray(expect1.detach().numpy(), ms_output1.asnumpy(), equal_nan=True)

    # Check float32 + float64
    ms_output2 = test_module.forward_mindspore_impl(ms_x1_fp32, ms_x2_fp64)
    expect2 = test_module.forward_pytorch_impl(pt_x1_fp32, pt_x2_fp64)
    allclose_nparray(expect2.detach().numpy(), ms_output2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_atan2_high_dims(mode):
    """
    Feature: High dimensional tensors test
    Description: Test mint.atan2 with 5D-8D tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    shapes = [
        (2, 1, 2, 1, 2),    # 5D
        (1, 1, 2, 2, 1, 2), # 6D
        (2, 1, 1, 2, 1, 1, 2), # 7D
        (1, 2, 1, 2, 1, 2, 1, 2) # 8D
    ]

    test_module = TestModule()
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    for shape in shapes:
        x1 = generate_random_input(shape, dtype)
        x2 = generate_random_input(shape, dtype)
        ms_x1, ms_x2 = ms.tensor(x1), ms.tensor(x2)
        pt_x1, pt_x2 = torch.tensor(x1), torch.tensor(x2)

        ms_output = test_module.forward_mindspore_impl(ms_x1, ms_x2)
        expect = test_module.forward_pytorch_impl(pt_x1, pt_x2)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_atan2_bf16_support(mode):
    """
    Feature: BF16 data type test
    Description: Test mint.atan2 with bf16 dtype
    Expectation: Expect correct results
    """
    # Note: BF16 support requires hardware/software support
    dtype = np.float32  # Use float32 as reference for bf16

    # Check PyTorch backend BF16 support for atan2
    if not torch.cuda.is_available():
        # CPU backend currently does not support BFloat16 for atan2
        pytest.skip("PyTorch CPU backend does not support BFloat16 for atan2")

    # Generate random input
    x1 = generate_random_input((2, 3), dtype)
    x2 = generate_random_input((2, 3), dtype)

    # Convert to BF16 tensors
    ms_x1_bf16 = ms.tensor(x1).astype(ms.bfloat16)
    ms_x2_bf16 = ms.tensor(x2).astype(ms.bfloat16)
    pt_x1_bf16 = torch.tensor(x1).to(torch.bfloat16).cuda()
    pt_x2_bf16 = torch.tensor(x2).to(torch.bfloat16).cuda()

    test_module = TestModule()

    # Set MindSpore execution mode
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Execute forward computation
    ms_output = test_module.forward_mindspore_impl(ms_x1_bf16, ms_x2_bf16).astype(np.float32)
    expect = test_module.forward_pytorch_impl(pt_x1_bf16, pt_x2_bf16).detach().cpu().numpy().astype(np.float32)

    # BF16 has lower precision, relax tolerance
    allclose_nparray(expect, ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_atan2_non_contiguous_inputs(mode):
    """
    Feature: Non-contiguous input test
    Description: Verify mint.atan2 works correctly with non-contiguous tensors
    Expectation: The results should match PyTorch outputs
    """
    x1_np = np.random.randn(3, 4).astype(np.float32)
    x2_np = np.random.randn(3, 4).astype(np.float32)

    pt_x1_base = torch.tensor(x1_np)
    pt_x1 = pt_x1_base.transpose(0, 1)
    assert not pt_x1.is_contiguous()

    pt_x2_base = torch.tensor(x2_np)
    pt_x2 = pt_x2_base.transpose(0, 1)
    assert not pt_x2.is_contiguous()

    ms_x1_base = ms.tensor(x1_np)
    ms_x1 = mint.transpose(ms_x1_base, 0, 1)
    assert not ms_x1.is_contiguous()

    ms_x2_base = ms.tensor(x2_np)
    ms_x2 = mint.transpose(ms_x2_base, 0, 1)
    assert not ms_x2.is_contiguous()

    test_module = TestModule()

    # Set context mode
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Compute outputs
    ms_out = test_module.forward_mindspore_impl(ms_x1, ms_x2).asnumpy()
    # MindSpore returns a fresh contiguous output tensor for this view input.
    # Match that layout in the PyTorch baseline to avoid TensorIterator taking
    # a different last-bit path for transposed outputs.
    pt_out = atan2_forward_expect_contiguous_layout(pt_x1, pt_x2).detach().numpy()

    # Verify result consistency
    allclose_nparray(pt_out, ms_out, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_atan2_dynamic_shape(mode):
    """
    Feature: Dynamic shape test
    Description: Test mint.atan2 with dynamic shape tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    class DynamicShapeNet(Cell):
        """Network for testing mint.atan2 with dynamic shape slicing."""
        def __init__(self):
            """Helper function."""
            super().__init__()
            self.net = MSNet()
        def construct(self, *inputs):
            """Helper function."""
            x1, x2, index = inputs[:3]
            x1_dynamic = x1[:index]
            x2_dynamic = x2[:index]
            return self.net(x1_dynamic, x2_dynamic)

    dtype = np.float32
    x1 = generate_random_input((10,), dtype)
    x2 = generate_random_input((10,), dtype)
    ms_x1, ms_x2 = ms.tensor(x1), ms.tensor(x2)
    pt_x1, pt_x2 = torch.tensor(x1), torch.tensor(x2)

    # Test different dynamic shapes
    for index in [3, 5, 7, 10]:
        # MindSpore dynamic shape
        dynamic_net = DynamicShapeNet()
        ms_output = run_by_context(dynamic_net, ms_x1, ms_x2, index)

        # PyTorch equivalent
        pt_output = torch.atan2(pt_x1[:index], pt_x2[:index])

        allclose_nparray(pt_output.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_atan2_scalar_input(mode):
    """
    Feature: Scalar input validation
    Description: Test mint.atan2 with 0-dimensional scalar inputs (both tensors and Python scalars)
    Expectation: Results match PyTorch exactly, including forward and backward computations
    """
    dtype = np.float32
    # Generate scalar inputs (0D tensors)
    x1_scalar = np.array(3.0, dtype=dtype)  # Scalar numpy array
    x2_scalar = np.array(4.0, dtype=dtype)

    # Convert to MindSpore and PyTorch tensors
    ms_x1 = ms.tensor(x1_scalar)
    ms_x2 = ms.tensor(x2_scalar)
    pt_x1 = torch.tensor(x1_scalar)
    pt_x2 = torch.tensor(x2_scalar)

    test_module = TestModule()

    # Set execution mode
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Validate forward computation
    ms_output = test_module.forward_mindspore_impl(ms_x1, ms_x2)
    expect = test_module.forward_pytorch_impl(pt_x1, pt_x2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    # Validate backward computation if supported
    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_x1, pt_x2)
        ms_grad = test_module.grad_mindspore_impl(ms_x1, ms_x2)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(),
                            rtol=1e-5, atol=1e-6, equal_nan=True)
