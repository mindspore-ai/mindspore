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
""" cat op test case """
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


def generate_random_input(shape, dtype):
    """
    Generate random input data for testing

    Args:
        shape (tuple): Shape of the tensor to generate
        dtype: Data type of the tensor

    Returns:
        numpy.ndarray: Random tensor with specified shape and dtype
    """
    return np.random.uniform(-1, 1, shape).astype(dtype)


class MSNet(Cell):
    """MindSpore network for cat operation"""

    def construct(self, *inputs):
        """
        Construct method for cat operation

        Args:
            *inputs: Variable number of input tensors, last input is the dimension

        Returns:
            Tensor: Concatenated tensor
        """
        out = mint.cat(inputs[:-1], inputs[-1])
        return out


class TestModule():
    """Test module for comparing PyTorch and MindSpore implementations"""

    def __init__(self):
        """Initialize the test module"""

    def forward_pytorch_impl(self, tensors, dim):
        """
        PyTorch forward implementation

        Args:
            tensors (list): List of PyTorch tensors to concatenate
            dim (int): Dimension along which to concatenate

        Returns:
            torch.Tensor: Concatenated tensor from PyTorch
        """
        self.pt_forward_out = torch.cat(tensors, dim)
        return self.pt_forward_out

    def grad_pytorch_impl(self, tensors, dim):
        """
        PyTorch gradient implementation

        Args:
            tensors (list): List of PyTorch tensors to concatenate
            dim (int): Dimension along which to concatenate

        Returns:
            list: List of gradient tensors from PyTorch
        """
        for t in tensors:
            t.requires_grad = True
        out = torch.cat(tensors, dim)

        tmp = np.random.randn(*list(self.pt_forward_out.shape))
        self.grad_output_np = np.array(tmp, self.pt_forward_out.detach().numpy().dtype)
        grad_output_pt = torch.tensor(self.grad_output_np)

        out.backward(grad_output_pt)
        grads = [x.grad for x in tensors]
        return grads

    def forward_mindspore_impl(self, tensors, dim):
        """
        MindSpore forward implementation

        Args:
            tensors (list): List of MindSpore tensors to concatenate
            dim (int): Dimension along which to concatenate

        Returns:
            mindspore.Tensor: Concatenated tensor from MindSpore
        """
        net = MSNet()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        out = net(*tensors, dim)
        return out

    def grad_mindspore_impl(self, tensors, dim):
        """
        MindSpore gradient implementation

        Args:
            tensors (list): List of MindSpore tensors to concatenate
            dim (int): Dimension along which to concatenate

        Returns:
            list: List of gradient tensors from MindSpore
        """
        net = MSNet()
        grad_output_ms = ms.tensor(self.grad_output_np)
        grad_net = GradOfAllInputs(net)
        grad_net.set_train()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            grad_net = jit(grad_net, backend="ms_backend", jit_level="O0")
        grad = grad_net(*tensors, dim, grad_output_ms)
        return list(grad)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_standard(mode):
    """
    Feature: Standard forward and backward functionality test
    Description: Test basic functionality of mint.cat function
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    y = generate_random_input((2, 3, 4), dtype)
    z = generate_random_input((2, 3, 4), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y), ms.tensor(z)]
    pt_tensors = [torch.tensor(x), torch.tensor(y), torch.tensor(z)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 0)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 0)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(), ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dim', [0, 1, 2, -1, -2, -3])
def test_cat_different_dims(mode, dim):
    """
    Feature: Concatenation test with different dimensions
    Description: Test mint.cat concatenation on different dimensions
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    y = generate_random_input((2, 3, 4), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, dim)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, dim)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, dim)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, dim)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(),
                             ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int32, np.int64])
def test_cat_different_dtypes(mode, dtype):
    """
    Feature: Concatenation test with different data types
    Description: Test mint.cat handling of different data types
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3), dtype)
    y = generate_random_input((2, 3), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 0)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 0)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(),
                             ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_different_shapes(mode):
    """
    Feature: Concatenation test with different tensor shapes
    Description: Test mint.cat handling of tensors with different shapes
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    y = generate_random_input((3, 3, 4), dtype)
    z = generate_random_input((1, 3, 4), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y), ms.tensor(z)]
    pt_tensors = [torch.tensor(x), torch.tensor(y), torch.tensor(z)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 0)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 0)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(),
                             ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_single_tensor(mode):
    """
    Feature: Single tensor concatenation test
    Description: Test mint.cat handling of single tensor
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    ms_tensors = [ms.tensor(x)]
    pt_tensors = [torch.tensor(x)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 0)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 0)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(),
                             ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_empty_tensor(mode):
    """
    Feature: Empty tensor concatenation test
    Description: Test mint.cat handling of empty tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((0, 3, 4), dtype)
    y = generate_random_input((2, 3, 4), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 0)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 0)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(),
                             ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_1d_tensors(mode):
    """
    Feature: 1D tensor concatenation test
    Description: Test mint.cat handling of 1D tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((3,), dtype)
    y = generate_random_input((4,), dtype)
    z = generate_random_input((2,), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y), ms.tensor(z)]
    pt_tensors = [torch.tensor(x), torch.tensor(y), torch.tensor(z)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 0)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 0)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(),
                             ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_high_dim_tensors(mode):
    """
    Feature: High-dimensional tensor concatenation test
    Description: Test mint.cat handling of high-dimensional tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4, 5), dtype)
    y = generate_random_input((2, 3, 4, 5), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 1)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 1)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 1)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 1)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(),
                             ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_large_tensors(mode):
    """
    Feature: Large tensor concatenation test
    Description: Test mint.cat handling of large tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((100, 50), dtype)
    y = generate_random_input((100, 50), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 1)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 1)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 1)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 1)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(),
                             ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_edge_cases(mode):
    """
    Feature: Edge cases test
    Description: Test mint.cat edge cases
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_tensors = [ms.tensor(x)]
    pt_tensors = [torch.tensor(x)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 0)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 0)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(),
                             ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_nan_inf(mode):
    """
    Feature: NaN and Inf values test
    Description: Test mint.cat handling of NaN and Inf values
    Expectation: Expect correct results
    """
    x = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float32)
    y = np.array([[5.0, 6.0], [np.inf, 8.0]], dtype=np.float32)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_boolean_tensor(mode):
    """
    Feature: Boolean tensor concatenation test
    Description: Test mint.cat handling of boolean tensors
    Expectation: Expect correct results
    """
    x = np.array([[True, False], [False, True]], dtype=np.bool_)
    y = np.array([[True, True], [False, False]], dtype=np.bool_)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_complex_tensor(mode):
    """
    Feature: Complex tensor concatenation test
    Description: Test mint.cat handling of complex tensors
    Expectation: Expect correct results
    """
    x = np.array([[1+2j, 3+4j], [5+6j, 7+8j]], dtype=np.complex64)
    y = np.array([[9+10j, 11+12j], [13+14j, 15+16j]], dtype=np.complex64)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_many_tensors(mode):
    """
    Feature: Multiple tensors concatenation test
    Description: Test mint.cat handling of multiple tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    tensors_data = []
    ms_tensors = []
    pt_tensors = []
    for i in range(10):
        data = generate_random_input((2, 3), dtype)
        tensors_data.append(data)
        ms_tensors.append(ms.tensor(data))
        pt_tensors.append(torch.tensor(data))

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 0)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 0)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(),
                             ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_negative_dim_large(mode):
    """
    Feature: Large negative dimension concatenation test
    Description: Test mint.cat handling of large negative dimensions
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4, 5), dtype)
    y = generate_random_input((2, 3, 4, 5), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, -2)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, -2)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, -2)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, -2)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(),
                             ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_very_large_tensors(mode):
    """
    Feature: Very large tensor concatenation test
    Description: Test mint.cat handling of very large tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((1000, 100), dtype)
    y = generate_random_input((1000, 100), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 1)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 1)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 1)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 1)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(),
                             ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_all_empty_tensors(mode):
    """
    Feature: All empty tensors concatenation test
    Description: Test mint.cat handling of all empty tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((0, 3, 4), dtype)
    y = generate_random_input((0, 3, 4), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_jit_mode(mode):
    """
    Feature: JIT mode test
    Description: Test mint.cat functionality in JIT mode
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    y = generate_random_input((2, 3), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 0)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 0)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(),
                             ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_1d_to_8d_tensors(mode):
    """
    Feature: 1D-8D tensor concatenation test
    Description: Test mint.cat handling of 1D to 8D tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    # Test 1D tensors
    x_1d = generate_random_input((3,), dtype)
    y_1d = generate_random_input((4,), dtype)
    ms_tensors_1d = [ms.tensor(x_1d), ms.tensor(y_1d)]
    pt_tensors_1d = [torch.tensor(x_1d), torch.tensor(y_1d)]
    test_module = TestModule()
    expect_1d = test_module.forward_pytorch_impl(pt_tensors_1d, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output_1d = test_module.forward_mindspore_impl(ms_tensors_1d, 0)
    allclose_nparray(expect_1d.detach().numpy(), ms_output_1d.asnumpy(),
                     equal_nan=True)

    # Test 8D tensors
    x_8d = generate_random_input((2, 2, 2, 2, 2, 2, 2, 2), dtype)
    y_8d = generate_random_input((2, 2, 2, 2, 2, 2, 2, 2), dtype)
    ms_tensors_8d = [ms.tensor(x_8d), ms.tensor(y_8d)]
    pt_tensors_8d = [torch.tensor(x_8d), torch.tensor(y_8d)]
    expect_8d = test_module.forward_pytorch_impl(pt_tensors_8d, 0)
    ms_output_8d = test_module.forward_mindspore_impl(ms_tensors_8d, 0)
    allclose_nparray(expect_8d.detach().numpy(), ms_output_8d.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int32, np.int64,
                                   np.bool_, np.complex64, np.complex128,
                                   np.float16])
def test_cat_all_dtypes(mode, dtype):
    """
    Feature: All data types concatenation test
    Description: Test mint.cat handling of all supported data types
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3), dtype)
    y = generate_random_input((2, 3), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 0)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 0)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(),
                             ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_broadcasting(mode):
    """
    Feature: Broadcasting test
    Description: Test mint.cat support for broadcasting
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    y = generate_random_input((2, 3), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 0)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 0)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(),
                             ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_forward_precision(mode):
    """
    Feature: Forward precision validation test
    Description: Test mint.cat forward propagation precision
    Expectation: Expect correct results
    """
    # Test high precision values
    x = np.array([[1e-10, 1e10], [1e-5, 1e5]], dtype=np.float64)
    y = np.array([[1e-8, 1e8], [1e-3, 1e3]], dtype=np.float64)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.cat backward propagation is single operator
    implementation
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    y = generate_random_input((2, 3), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 0)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 0)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(),
                             ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.cat functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    y = generate_random_input((2, 3), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test functional interface
    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_cat_vmap_support(mode, batch_size):
    """
    Feature: Vmap support test
    Description: Test mint.cat support for vmap
    Expectation: Expect correct results
    """
    dtype = np.float32
    # Create batch data
    x = generate_random_input((batch_size, 2, 3), dtype)
    y = generate_random_input((batch_size, 2, 3), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 1)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 1)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 1)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 1)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(),
                             ms_g.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_zero_bias_with_torch(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.cat and torch_cpu computation
    results
    Expectation: Expect complete consistency with torch_cpu results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    y = generate_random_input((2, 3), dtype)
    ms_tensors = [ms.tensor(x), ms.tensor(y)]
    pt_tensors = [torch.tensor(x), torch.tensor(y)]
    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensors, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensors, 0)
    # Use stricter precision requirements
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(),
                     rtol=1e-7, atol=1e-7, equal_nan=True)

    if needs_backward(dtype):
        expect_grad = test_module.grad_pytorch_impl(pt_tensors, 0)
        ms_grad = test_module.grad_mindspore_impl(ms_tensors, 0)
        for expect_g, ms_g in zip(expect_grad, ms_grad):
            allclose_nparray(expect_g.detach().numpy(),
                             ms_g.asnumpy(),
                             rtol=1e-7, atol=1e-7, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cat_input_range_validation(mode):
    """
    Feature: Input range validation test
    Description: Test mint.cat validation of input value ranges
    Expectation: Expect correct results
    """
    # Test extremely large values
    x_large = np.array([[1e38, -1e38], [1e20, -1e20]], dtype=np.float32)
    y_large = np.array([[1e30, -1e30], [1e15, -1e15]], dtype=np.float32)
    ms_tensors_large = [ms.tensor(x_large), ms.tensor(y_large)]
    pt_tensors_large = [torch.tensor(x_large), torch.tensor(y_large)]
    test_module = TestModule()
    expect_large = test_module.forward_pytorch_impl(pt_tensors_large, 0)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output_large = test_module.forward_mindspore_impl(ms_tensors_large, 0)
    allclose_nparray(expect_large.detach().numpy(), ms_output_large.asnumpy(),
                     equal_nan=True)

    # Test extremely small values
    x_small = np.array([[1e-38, -1e-38], [1e-20, -1e-20]], dtype=np.float32)
    y_small = np.array([[1e-30, -1e-30], [1e-15, -1e-15]], dtype=np.float32)
    ms_tensors_small = [ms.tensor(x_small), ms.tensor(y_small)]
    pt_tensors_small = [torch.tensor(x_small), torch.tensor(y_small)]
    expect_small = test_module.forward_pytorch_impl(pt_tensors_small, 0)
    ms_output_small = test_module.forward_mindspore_impl(ms_tensors_small, 0)
    allclose_nparray(expect_small.detach().numpy(), ms_output_small.asnumpy(),
                     equal_nan=True)
