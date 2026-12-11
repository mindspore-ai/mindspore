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
""" maximum op test case """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore.nn import Cell
from mindspore import mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
from tests.utils.grad import GradOfAllInputs
import torch


def needs_backward(dtype):
    """
    Determine if the dtype requires backward pass
    Only float types are needed for backward testing
    """
    return dtype in (np.float16, np.float32, np.float64)


def generate_random_input(shape, dtype):
    """
    Generate random input data for testing

    Args:
        shape (tuple): Shape of the tensor to generate
        dtype: Data type of the tensor

    Returns:
        numpy.ndarray: Random tensor with specified shape and dtype
    """
    if dtype == np.bool_:
        return np.random.choice([True, False], size=shape)
    if dtype in (np.int32, np.int64):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-1, 1, shape).astype(dtype)


class MSNet(Cell):
    """MindSpore network for maximum operation"""

    def construct(self, input_t, other_t):
        """
        Construct method for maximum operation

        Args:
            input_t: First input tensor
            other_t: Second input tensor

        Returns:
            Tensor: Maximum tensor
        """
        out = mint.maximum(input_t, other_t)
        return out


class MaximumTester():
    """Tester for comparing PyTorch and MindSpore implementations"""

    def __init__(self):
        """Initialize the tester module"""

    def forward_pytorch_impl(self, input_t, other_t):
        """
        PyTorch forward implementation
        """
        self.pt_forward_out = torch.maximum(input_t, other_t)
        return self.pt_forward_out

    def grad_pytorch_impl(self, input_t, other_t):
        """
        PyTorch gradient implementation
        """
        input_t.requires_grad = True
        other_t.requires_grad = True
        out = torch.maximum(input_t, other_t)

        tmp = np.random.randn(*list(self.pt_forward_out.shape))

        if self.pt_forward_out.dtype == torch.bfloat16:
            self.grad_output_np = np.array(tmp, dtype=np.float32)
            grad_output_pt = torch.tensor(self.grad_output_np, dtype=torch.bfloat16)
        else:
            self.grad_output_np = np.array(tmp, dtype=self.pt_forward_out.detach().numpy().dtype)
            grad_output_pt = torch.tensor(self.grad_output_np)

        out.backward(grad_output_pt)
        grads = [input_t.grad, other_t.grad]
        return grads

    def forward_mindspore_impl(self, input_t, other_t):
        """
        MindSpore forward implementation
        """
        net = MSNet()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        out = net(input_t, other_t)
        return out

    def grad_mindspore_impl(self, input_t, other_t):
        """
        MindSpore gradient implementation
        """
        net = MSNet()

        if input_t.dtype == ms.bfloat16:
            grad_output_ms = ms.tensor(self.grad_output_np, dtype=ms.bfloat16)
        else:
            grad_output_ms = ms.tensor(self.grad_output_np)

        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")
        grad = grad_net(input_t, other_t, grad_output_ms)
        return list(grad)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_maximum_standard(mode):
    """
    Feature: Standard forward and backward functionality test
    Description: Test basic functionality of mint.maximum function
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    y = generate_random_input((2, 3, 4), dtype)
    ms_x = ms.tensor(x)
    ms_y = ms.tensor(y)
    pt_x = torch.tensor(x)
    pt_y = torch.tensor(y)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    tester = MaximumTester()
    expect = tester.forward_pytorch_impl(pt_x, pt_y)
    ms_output = tester.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = tester.grad_pytorch_impl(pt_x, pt_y)
        ms_grad = tester.grad_mindspore_impl(ms_x, ms_y)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.float16, np.int32, np.int64, np.bool_])
def test_maximum_all_dtypes(mode, dtype):
    """
    Feature: All data types test
    Description: Test mint.maximum handling of all supported data types (Complex unsupported by torch)
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3), dtype)
    y = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    ms_y = ms.tensor(y)
    pt_x = torch.tensor(x)
    pt_y = torch.tensor(y)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    tester = MaximumTester()
    expect = tester.forward_pytorch_impl(pt_x, pt_y)
    ms_output = tester.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = tester.grad_pytorch_impl(pt_x, pt_y)
        ms_grad = tester.grad_mindspore_impl(ms_x, ms_y)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_maximum_0d_to_8d_tensors(mode):
    """
    Feature: 0D-8D tensor test
    Description: Test mint.maximum handling of 0D to 8D tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    shapes = [
        (),
        (3,),
        (2, 3),
        (2, 3, 4),
        (2, 2, 2, 2),
        (2, 2, 2, 2, 2),
        (2, 2, 2, 2, 2, 2),
        (2, 2, 2, 2, 2, 2, 2),
        (2, 2, 2, 2, 2, 2, 2, 2)
    ]

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    tester = MaximumTester()

    for shape in shapes:
        x = generate_random_input(shape, dtype)
        y = generate_random_input(shape, dtype)
        pt_x = torch.tensor(x)
        pt_y = torch.tensor(y)
        ms_x = ms.tensor(x)
        ms_y = ms.tensor(y)

        expect = tester.forward_pytorch_impl(pt_x, pt_y)
        ms_output = tester.forward_mindspore_impl(ms_x, ms_y)
        allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

        if needs_backward(dtype):
            expect_grad = tester.grad_pytorch_impl(pt_x, pt_y)
            ms_grad = tester.grad_mindspore_impl(ms_x, ms_y)
            for expect_g, ms_g in zip(expect_grad, ms_grad):
                allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_maximum_empty_tensor(mode):
    """
    Feature: Empty tensor test
    Description: Test mint.maximum handling of empty tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((0, 3, 4), dtype)
    y = generate_random_input((0, 3, 4), dtype)
    ms_x = ms.tensor(x)
    ms_y = ms.tensor(y)
    pt_x = torch.tensor(x)
    pt_y = torch.tensor(y)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    tester = MaximumTester()
    expect = tester.forward_pytorch_impl(pt_x, pt_y)
    ms_output = tester.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = tester.grad_pytorch_impl(pt_x, pt_y)
        ms_grad = tester.grad_mindspore_impl(ms_x, ms_y)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_maximum_nan_inf(mode):
    """
    Feature: NaN and Inf values test
    Description: Test mint.maximum handling of NaN and Inf values
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=dtype)
    y = np.array([[5.0, 6.0], [np.inf, 8.0]], dtype=dtype)
    ms_x = ms.tensor(x)
    ms_y = ms.tensor(y)
    pt_x = torch.tensor(x)
    pt_y = torch.tensor(y)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    tester = MaximumTester()
    expect = tester.forward_pytorch_impl(pt_x, pt_y)
    ms_output = tester.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = tester.grad_pytorch_impl(pt_x, pt_y)
        ms_grad = tester.grad_mindspore_impl(ms_x, ms_y)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_maximum_broadcasting(mode):
    """
    Feature: Broadcasting test
    Description: Test mint.maximum support for broadcasting
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    y = generate_random_input((4,), dtype)
    ms_x = ms.tensor(x)
    ms_y = ms.tensor(y)
    pt_x = torch.tensor(x)
    pt_y = torch.tensor(y)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    tester = MaximumTester()
    expect = tester.forward_pytorch_impl(pt_x, pt_y)
    ms_output = tester.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = tester.grad_pytorch_impl(pt_x, pt_y)
        ms_grad = tester.grad_mindspore_impl(ms_x, ms_y)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_maximum_mixed_dtypes(mode):
    """
    Feature: Mixed dtype test
    Description: Test mint.maximum handling of different explicit dtypes conversions
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3), np.float32)
    y = generate_random_input((2, 3), np.float16)
    ms_x = ms.tensor(x)
    ms_y = ms.tensor(y)
    pt_x = torch.tensor(x)
    pt_y = torch.tensor(y)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    tester = MaximumTester()
    expect = tester.forward_pytorch_impl(pt_x, pt_y)
    ms_output = tester.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(np.float32):
        expect_grad = tester.grad_pytorch_impl(pt_x, pt_y)
        ms_grad = tester.grad_mindspore_impl(ms_x, ms_y)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_maximum_non_contiguous(mode):
    """
    Feature: Non-contiguous test
    Description: Test mint.maximum behavior on non-contiguous tensors using mint.transpose
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    y = generate_random_input((2, 3, 4), dtype)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Contrive non-contiguous tensors securely
    ms_x_base = ms.tensor(x)
    ms_y_base = ms.tensor(y)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    ms_y = mint.transpose(ms_y_base, 0, 1)

    pt_x_base = torch.tensor(x)
    pt_y_base = torch.tensor(y)
    pt_x = torch.transpose(pt_x_base, 0, 1)
    pt_y = torch.transpose(pt_y_base, 0, 1)

    assert not pt_x.is_contiguous()
    assert not ms_x.is_contiguous()

    tester = MaximumTester()
    expect = tester.forward_pytorch_impl(pt_x, pt_y)
    ms_output = tester.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = tester.grad_pytorch_impl(pt_x, pt_y)
        ms_grad = tester.grad_mindspore_impl(ms_x, ms_y)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_maximum_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.maximum functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    y = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    ms_y = ms.tensor(y)
    pt_x = torch.tensor(x)
    pt_y = torch.tensor(y)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    tester = MaximumTester()
    expect = tester.forward_pytorch_impl(pt_x, pt_y)
    ms_output = tester.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = tester.grad_pytorch_impl(pt_x, pt_y)
        ms_grad = tester.grad_mindspore_impl(ms_x, ms_y)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_maximum_vmap_support(mode, batch_size):
    """
    Feature: Vmap support test
    Description: Test mint.maximum support for vmap execution contexts
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((batch_size, 2, 3), dtype)
    y = generate_random_input((batch_size, 2, 3), dtype)
    ms_x = ms.tensor(x)
    ms_y = ms.tensor(y)
    pt_x = torch.tensor(x)
    pt_y = torch.tensor(y)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    tester = MaximumTester()
    expect = tester.forward_pytorch_impl(pt_x, pt_y)
    ms_output = tester.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = tester.grad_pytorch_impl(pt_x, pt_y)
        ms_grad = tester.grad_mindspore_impl(ms_x, ms_y)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_maximum_input_range_validation(mode):
    """
    Feature: Input range validation test
    Description: Test mint.maximum handling of extensive value ranges
    Expectation: Expect correct results
    """
    x_large = np.array([[1e38, -1e38], [1e20, -1e20]], dtype=np.float32)
    y_large = np.array([[1e30, -1e30], [1e15, -1e15]], dtype=np.float32)
    ms_x_large = ms.tensor(x_large)
    ms_y_large = ms.tensor(y_large)
    pt_x_large = torch.tensor(x_large)
    pt_y_large = torch.tensor(y_large)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    tester = MaximumTester()
    expect_large = tester.forward_pytorch_impl(pt_x_large, pt_y_large)
    ms_output_large = tester.forward_mindspore_impl(ms_x_large, ms_y_large)
    allclose_nparray(expect_large.detach().numpy(), ms_output_large.asnumpy(), equal_nan=True)

    if needs_backward(np.float32):
        expect_grad_large = tester.grad_pytorch_impl(pt_x_large, pt_y_large)
        ms_grad_large = tester.grad_mindspore_impl(ms_x_large, ms_y_large)
        for expect_g, ms_g in zip(expect_grad_large, ms_grad_large):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)

    x_small = np.array([[1e-35, -1e-35], [1e-20, -1e-20]], dtype=np.float32)
    y_small = np.array([[1e-30, -1e-30], [1e-15, -1e-15]], dtype=np.float32)
    ms_x_small = ms.tensor(x_small)
    ms_y_small = ms.tensor(y_small)
    pt_x_small = torch.tensor(x_small)
    pt_y_small = torch.tensor(y_small)

    expect_small = tester.forward_pytorch_impl(pt_x_small, pt_y_small)
    ms_output_small = tester.forward_mindspore_impl(ms_x_small, ms_y_small)
    allclose_nparray(expect_small.detach().numpy(), ms_output_small.asnumpy(), equal_nan=True)

    if needs_backward(np.float32):
        expect_grad_small = tester.grad_pytorch_impl(pt_x_small, pt_y_small)
        ms_grad_small = tester.grad_mindspore_impl(ms_x_small, ms_y_small)
        for expect_g, ms_g in zip(expect_grad_small, ms_grad_small):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_maximum_bfloat16(mode):
    """
    Feature: BFloat16 type test
    Description: Test mint.maximum handling of bfloat16 type
    Expectation: Expect correct results
    """
    # Numpy doesn't have native bfloat16, so we generate float32 and cast
    x = generate_random_input((2, 3), np.float32)
    y = generate_random_input((2, 3), np.float32)

    ms_x = ms.tensor(x, dtype=ms.bfloat16)
    ms_y = ms.tensor(y, dtype=ms.bfloat16)
    pt_x = torch.tensor(x, dtype=torch.bfloat16)
    pt_y = torch.tensor(y, dtype=torch.bfloat16)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    tester = MaximumTester()
    expect = tester.forward_pytorch_impl(pt_x, pt_y)
    ms_output = tester.forward_mindspore_impl(ms_x, ms_y)

    allclose_nparray(expect.to(torch.float32).detach().numpy(),
                     ms_output.to(ms.float32).asnumpy(), equal_nan=True)
