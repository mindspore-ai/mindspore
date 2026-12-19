# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
# pylint: disable=unused-variable
""" less op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore.nn import Cell
from mindspore import mint, jit
from mindspore import ops
from mindspore import vmap
import torch
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype, low=-1.0, high=1.0):
    """Generate test data."""
    if dtype == np.bool_:
        return np.random.choice([True, False], size=shape)
    return np.random.uniform(low, high, shape).astype(dtype)


class MSNet(Cell):
    """MindSpore network for less operation"""
    def construct(self, *inputs):
        """Helper function."""
        x, y = inputs[0], inputs[1]
        return mint.less(x, y)


class LessTestHelper:
    """Helper class for comparing PyTorch and MindSpore implementations"""

    def __init__(self):
        """Helper function."""
        self.pt_forward_out = None

    def forward_pytorch_impl(self, x, y):
        """Helper function."""
        self.pt_forward_out = torch.less(x, y)
        return self.pt_forward_out

    def forward_mindspore_impl(self, x, y):
        """Helper function."""
        net = MSNet()
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        return net(x, y)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.int32, np.int64])
def test_less_basic(mode, dtype):
    """
    Feature: Basic functionality of less operation
    Description: Test basic forward functionality of mint.less for tensor-tensor comparison
    Expectation: Results from MindSpore should match PyTorch results
    """
    x = generate_random_input((2, 3), dtype)
    y = generate_random_input((2, 3), dtype)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = LessTestHelper()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)

    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_less_empty_tensor(mode):
    """
    Feature: Less operation with empty tensors
    Description: Test mint.less handling of empty tensor inputs
    Expectation: Results from MindSpore should match PyTorch results for empty tensors
    """
    x = np.array([], dtype=np.float32)
    y = np.array([], dtype=np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = LessTestHelper()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_less_broadcast(mode):
    """
    Feature: Less operation with broadcasting
    Description: Test mint.less handling of tensor broadcasting during comparison
    Expectation: Broadcasting behavior should match PyTorch results
    """
    x = generate_random_input((2, 3, 1), np.float32)
    y = generate_random_input((1, 3), np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = LessTestHelper()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_less_nan_inf(mode):
    """
    Feature: Less operation with NaN and Inf values
    Description: Test mint.less handling of tensors containing NaN and Inf values
    Expectation: Results should correctly handle NaN and Inf values as in PyTorch
    """
    x = np.array([np.nan, np.inf, -np.inf, 1.0], dtype=np.float32)
    y = np.array([1.0, 2.0, 3.0, np.nan], dtype=np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = LessTestHelper()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [(), (1,), (2, 2), (2, 2, 2), (2, 2, 2, 2), (2, 2, 2, 2, 2),
                                   (2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2, 2, 2), (1, 1, 1, 1, 1, 1, 1, 1)])
def test_less_multi_dim(mode, shape):
    """
    Feature: Less operation with multi-dimensional tensors
    Description: Test mint.less handling of tensors with different dimensions (0D to 8D)
    Expectation: Comparison should work correctly for all tested dimensions
    """
    x = generate_random_input(shape, np.float32)
    y = generate_random_input(shape, np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = LessTestHelper()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_less_non_contiguous(mode):
    """
    Feature: Less operation with non-contiguous tensors
    Description: Test mint.less handling of non-contiguous (sliced) tensor inputs
    Expectation: Results should match PyTorch for non-contiguous tensor inputs
    """
    x = generate_random_input((4, 4), np.float32)
    y = generate_random_input((4, 4), np.float32)
    pt_x_base, pt_y_base = torch.tensor(x), torch.tensor(y)
    pt_x, pt_y = pt_x_base.transpose(0, 1), pt_y_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    assert not pt_y.is_contiguous()

    ms_x_base, ms_y_base = ms.tensor(x), ms.tensor(y)
    ms_x, ms_y = mint.transpose(ms_x_base, 0, 1), mint.transpose(ms_y_base, 0, 1)
    assert not ms_x.is_contiguous()
    assert not ms_y.is_contiguous()

    test_module = LessTestHelper()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.bool_
])
def test_less_all_dtypes(dtype):
    """
    Feature: Less operation with different data types
    Description: Test mint.less handling of various supported data types
    Expectation: Comparison should work correctly for all tested data types
    """
    x = generate_random_input((3,), dtype)
    y = generate_random_input((3,), dtype)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = LessTestHelper()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_less_dynamic_shape():
    """
    Feature: Less operation with dynamic shapes
    Description: Test mint.less handling of dynamic shape tensors
    Expectation: Should correctly compute results with dynamic input shapes
    """
    ms.context.set_context(mode=ms.GRAPH_MODE)
    x_dyn = ms.Tensor(shape=[None, 3], dtype=ms.float32)
    y_dyn = ms.Tensor(shape=[None, 3], dtype=ms.float32)
    net = MSNet()
    net.set_inputs(x_dyn, y_dyn)

    x = generate_random_input((2, 3), np.float32)
    y = generate_random_input((2, 3), np.float32)
    out1 = net(ms.tensor(x), ms.tensor(y))
    assert out1.shape == (2, 3)
    assert out1.dtype == ms.bool_

    x2 = generate_random_input((5, 3), np.float32)
    y2 = generate_random_input((5, 3), np.float32)
    out2 = net(ms.tensor(x2), ms.tensor(y2))
    assert out2.shape == (5, 3)
    assert out2.dtype == ms.bool_


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_less_value_range():
    """
    Feature: Less operation with extreme values
    Description: Test mint.less handling of tensors with extreme value ranges
    Expectation: Should correctly handle extreme values
    """
    x = np.array([np.finfo(np.float32).max, -np.finfo(np.float32).max, 0.0], dtype=np.float32)
    y = np.array([1.0, -1.0, 0.0], dtype=np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = LessTestHelper()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)
    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_less_functional():
    """
    Feature: Functional API for less operation
    Description: Test the functional interface of less operation
    Expectation: Functional API should produce correct results with expected shape
    """
    x = generate_random_input((2, 2), np.float32)
    y = generate_random_input((2, 2), np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    out = ops.less(ms_x, ms_y)
    assert out.shape == (2, 2)
    assert out.dtype == ms.bool_


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('batch', [8, 16, 32, 64, 128])
def test_less_vmap(batch):
    """
    Feature: Less operation with vmap support
    Description: Test mint.less compatibility with vmap for batch processing
    Expectation: vmap should correctly apply less operation across batch dimensions
    """
    x = generate_random_input((batch, 3), np.float32)
    y = generate_random_input((batch, 3), np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)

    def less_func(a, b):
        """Helper function."""
        return mint.less(a, b)

    out = vmap(less_func)(ms_x, ms_y)
    assert out.shape == (batch, 3)
    assert out.dtype == ms.bool_


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('dtype1, dtype2', [
    (np.float32, np.int32),
    (np.float64, np.float32),
    (np.int32, np.int64),
    (np.int8, np.int16),
])
def test_less_implicit_cast(dtype1, dtype2):
    """
    Feature: Implicit type casting in less operation
    Description: Test mint.less handling of implicit type casting between different dtypes
    Expectation: Type casting behavior and results should match PyTorch results
    """
    x = generate_random_input((2, 2), dtype1)
    y = generate_random_input((2, 2), dtype2)

    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = LessTestHelper()
    ms_out = test_module.forward_mindspore_impl(ms_x, ms_y)
    pt_out = torch.less(pt_x, pt_y)

    assert ms_out.dtype == ms.bool_
    assert pt_out.dtype == torch.bool
    allclose_nparray(ms_out.asnumpy(), pt_out.detach().numpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_less_equal_values(mode):
    """
    Feature: Less operation with equal values
    Description: Test mint.less handling of equal values
    Expectation: Should return False for equal values
    """
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    y = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = LessTestHelper()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    assert not ms_output.any()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_less_scalar_tensor(mode):
    """
    Feature: Less operation with scalar tensors
    Description: Test mint.less handling of scalar (0D) tensors
    Expectation: Should correctly compare scalar tensors
    """
    x = np.array(3.0, dtype=np.float32)
    y = np.array(5.0, dtype=np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = LessTestHelper()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_less_negative_values(mode):
    """
    Feature: Less operation with negative values
    Description: Test mint.less handling of negative values
    Expectation: Should correctly compare negative values
    """
    x = np.array([-5.0, -2.0, -10.0, -1.0], dtype=np.float32)
    y = np.array([-3.0, -2.0, -8.0, -2.0], dtype=np.float32)
    ms_x, ms_y = ms.tensor(x), ms.tensor(y)
    pt_x, pt_y = torch.tensor(x), torch.tensor(y)

    test_module = LessTestHelper()
    expect = test_module.forward_pytorch_impl(pt_x, pt_y)
    ms.context.set_context(mode=ms.PYNATIVE_MODE if mode == 'pynative' else ms.GRAPH_MODE, jit_level="O0")
    ms_output = test_module.forward_mindspore_impl(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
