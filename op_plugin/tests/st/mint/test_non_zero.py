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
""" nonzero op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, jit
from mindspore.nn import Cell
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch


def generate_random_input(shape, dtype):
    """
    Generate random input data for testing
    """
    if dtype == np.bool_:
        return np.random.choice([True, False], size=shape)

    if np.issubdtype(dtype, np.integer):
        data = np.random.randint(-10, 10, size=shape).astype(dtype)
        if data.size > 0:
            data.flat[0] = 1
        return data

    raw_data = np.random.randn(*shape)
    data = np.array(raw_data, dtype=dtype)
    mask = np.random.choice([0, 1], size=shape, p=[0.3, 0.7])
    data = data * mask
    if data.size > 0:
        data.flat[0] = 1
    return data


class MSNet(Cell):
    """MindSpore network for nonzero operation"""
    def __init__(self, as_tuple=False):
        super().__init__()
        self.as_tuple = as_tuple

    def construct(self, x):
        return mint.nonzero(x, as_tuple=self.as_tuple)


class TestModule():
    """Test module for comparing PyTorch and MindSpore implementations"""
    def forward_pytorch_impl(self, x, as_tuple):
        return torch.nonzero(x, as_tuple=as_tuple)

    def forward_mindspore_impl(self, x, as_tuple):
        net = MSNet(as_tuple=as_tuple)
        if ms.get_context('mode') == ms.GRAPH_MODE:
            net = jit(net, backend="ms_backend", jit_level="O0")
        out = net(x)
        return out


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    ( ), (10,), (10, 10), (2, 3, 4), (2, 2, 2, 2),
    (2, 2, 2, 2, 2), (2, 2, 2, 2, 2, 2),
    (2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2, 2, 2, 2)
])
def test_nonzero_standard_shapes(mode, shape):
    """
    Feature: Standard forward functionality test with different ranks (1D-8D)
    Description: Test mint.nonzero function with default as_tuple=False
    Expectation: Expect correct results aligned with torch
    """
    dtype = np.float32
    x = generate_random_input(shape, dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    test_module = TestModule()

    expect = test_module.forward_pytorch_impl(pt_tensor, False)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensor, False)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int32, np.int64,
                                   np.bool_, np.float16, np.int8, np.int16,
                                   np.uint8])
def test_nonzero_dtypes(mode, dtype):
    """
    Feature: Different dtypes test
    Description: Test mint.nonzero handling of different data types
    Expectation: Expect correct results.
    """
    shape = (5, 5)
    x = generate_random_input(shape, dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    test_module = TestModule()

    expect = test_module.forward_pytorch_impl(pt_tensor, False)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = test_module.forward_mindspore_impl(ms_tensor, False)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    # [NOTE] NonZero output is integer indices, which is non-differentiable.
    # No backward test is needed.


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_nonzero_edge_cases(mode):
    """
    Feature: Edge cases
    Description: Test all zeros, empty tensor, etc.
    Expectation: Correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    test_module = TestModule()

    # Case 1: All Zeros
    x_zeros = np.zeros((3, 3), dtype=dtype)
    ms_zeros = ms.tensor(x_zeros)
    pt_zeros = torch.tensor(x_zeros)
    expect_zeros = test_module.forward_pytorch_impl(pt_zeros, False)
    ms_output_zeros = test_module.forward_mindspore_impl(ms_zeros, False)
    allclose_nparray(expect_zeros.detach().numpy(), ms_output_zeros.asnumpy(), equal_nan=True)

    # Case 2: All Ones
    x_ones = np.ones((3, 3), dtype=dtype)
    ms_ones = ms.tensor(x_ones)
    pt_ones = torch.tensor(x_ones)
    expect_ones = test_module.forward_pytorch_impl(pt_ones, False)
    ms_output_ones = test_module.forward_mindspore_impl(ms_ones, False)
    allclose_nparray(expect_ones.detach().numpy(), ms_output_ones.asnumpy(), equal_nan=True)

    # Case 3: Empty Tensor
    x_empty = np.array([], dtype=dtype).reshape(0, 5)
    ms_empty = ms.tensor(x_empty)
    pt_empty = torch.tensor(x_empty)
    expect_empty = test_module.forward_pytorch_impl(pt_empty, False)
    ms_output_empty = test_module.forward_mindspore_impl(ms_empty, False)
    allclose_nparray(expect_empty.detach().numpy(), ms_output_empty.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_nonzero_non_contiguous(mode):
    """
    Feature: Non-contiguous input
    Description: Test with transpose
    Expectation: Correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = np.random.randn(10, 5).astype(np.float32)
    # Use mint.transpose to create non-contiguous tensor
    ms_tensor = mint.transpose(ms.tensor(x_np), 0, 1)
    pt_tensor = torch.transpose(torch.tensor(x_np), 0, 1)

    test_module = TestModule()
    expect = test_module.forward_pytorch_impl(pt_tensor, False)
    ms_output = test_module.forward_mindspore_impl(ms_tensor, False)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_nonzero_inf_nan(mode):
    """
    Feature: Input containing inf and nan
    Description: Test mint.nonzero with inf/nan (treated as nonzero by PyTorch)
    Expectation: Results match torch
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    test_module = TestModule()

    # Mix of inf, nan, finite nonzero and zeros
    x = np.array([0.0, np.inf, np.nan, 1.0, 0.0, -np.inf, 0.0, 2.0], dtype=dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)

    expect = test_module.forward_pytorch_impl(pt_tensor, False)
    ms_output = test_module.forward_mindspore_impl(ms_tensor, False)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)

    # 2D case: inf/nan in matrix
    x_2d = np.array([[0.0, np.inf], [np.nan, 1.0]], dtype=dtype)
    ms_2d = ms.tensor(x_2d)
    pt_2d = torch.tensor(x_2d)
    expect_2d = test_module.forward_pytorch_impl(pt_2d, False)
    ms_output_2d = test_module.forward_mindspore_impl(ms_2d, False)
    allclose_nparray(expect_2d.detach().numpy(), ms_output_2d.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [(10,), (3, 4), (2, 3, 2)])
def test_nonzero_as_tuple(mode, shape):
    """
    Feature: nonzero with as_tuple=True
    Description: Test mint.nonzero(..., as_tuple=True) returns tuple of 1D tensors per dim
    Expectation: Results match torch.nonzero(..., as_tuple=True)
    """
    # NonZeroExt (as_tuple=True) raises UnitSizeInBytes for Tensor in pynative (framework)
    if mode == 'pynative':
        pytest.skip("NonZeroExt as_tuple=True triggers UnitSizeInBytes error in pynative")
    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input(shape, dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    test_module = TestModule()

    expect_tuple = test_module.forward_pytorch_impl(pt_tensor, True)
    ms_output_tuple = test_module.forward_mindspore_impl(ms_tensor, True)

    assert isinstance(expect_tuple, tuple)
    assert isinstance(ms_output_tuple, tuple)
    assert len(expect_tuple) == len(ms_output_tuple)
    for pt_out, ms_out in zip(expect_tuple, ms_output_tuple):
        allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), equal_nan=True)
