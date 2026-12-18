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
""" bitwise_not op test case """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch


np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate test data for bitwise_not."""
    if np.issubdtype(dtype, np.integer):
        if np.issubdtype(dtype, np.signedinteger):
            iinfo = np.iinfo(dtype)
            return np.random.randint(iinfo.min, iinfo.max + 1, shape, dtype=dtype)
        iinfo = np.iinfo(dtype)
        return np.random.randint(0, iinfo.max + 1, shape, dtype=dtype)
    if dtype == np.bool_:
        return np.random.choice([False, True], shape, [0.5, 0.5])
    return np.random.randn(*shape).astype(dtype)


def generate_expect_forward_output(x):
    """Generate expected output using PyTorch bitwise_not."""
    return torch.bitwise_not(x)


def bitwise_not_forward_func(x):
    """MindSpore forward function wrapper."""
    return mint.bitwise_not(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.int8, np.int16, np.int32, np.int64,
                                    np.uint8, np.bool_])
def test_bitwise_not_std(mode, dtype):
    """
    Feature: standard forward features.
    Description: test function bitwise_not with various dtypes.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), dtype)
    expect = generate_expect_forward_output(torch.tensor(x))

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = bitwise_not_forward_func(ms_x)
    else:
        output = (jit(bitwise_not_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),  # 0D
    (1,),  # 1D
    (2, 3),  # 2D
    (2, 3, 4),  # 3D
    (2, 2, 3, 4),  # 4D
    (2, 2, 2, 3, 4),  # 5D
    (2, 1, 2, 2, 3, 4),  # 6D
    (1, 2, 1, 2, 2, 3, 4),  # 7D
    (2, 1, 2, 1, 2, 2, 3, 4),  # 8D
])
def test_bitwise_not_dimensions(mode, shape):
    """
    Feature: dimension coverage for bitwise_not operator.
    Description: test bitwise_not with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x = generate_random_input(shape, np.int32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)

    if mode == 'pynative':
        output = bitwise_not_forward_func(ms.Tensor(x))
    else:
        output = (jit(bitwise_not_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_bitwise_not_empty_tensor(mode):
    """
    Feature: empty tensor support for bitwise_not operator.
    Description: test bitwise_not with empty tensors.
    Expectation: results match PyTorch implementation.
    """
    shapes = [(0,), (2, 0), (0, 3, 4)]

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    for shape in shapes:
        x = np.random.randint(-128, 127, shape, dtype=np.int8)
        torch_x = torch.tensor(x)
        expect = generate_expect_forward_output(torch_x)

        if mode == 'pynative':
            output = bitwise_not_forward_func(ms.Tensor(x))
        else:
            output = (jit(bitwise_not_forward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms.Tensor(x))

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_bitwise_not_bool_type(mode):
    """
    Feature: boolean type support for bitwise_not operator.
    Description: test bitwise_not with boolean tensors.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input((3, 4, 5), np.bool_)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = bitwise_not_forward_func(ms.Tensor(x))
    else:
        output = (jit(bitwise_not_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.int8, np.int16, np.int32, np.int64])
def test_bitwise_not_signed_integers(mode, dtype):
    """
    Feature: signed integer type coverage for bitwise_not operator.
    Description: test bitwise_not with various signed integer dtypes.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input((2, 3, 4), dtype)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = bitwise_not_forward_func(ms.Tensor(x))
    else:
        output = (jit(bitwise_not_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.uint8])
def test_bitwise_not_unsigned_integers(mode, dtype):
    """
    Feature: unsigned integer type coverage for bitwise_not operator.
    Description: test bitwise_not with unsigned integer dtypes.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input((2, 3, 4), dtype)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = bitwise_not_forward_func(ms.Tensor(x))
    else:
        output = (jit(bitwise_not_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_bitwise_not_special_values(mode):
    """
    Feature: special value handling for bitwise_not operator.
    Description: test bitwise_not with special values like 0, -1, max/min values.
    Expectation: results match PyTorch implementation.
    """
    special_values = [
        np.array([0, -1, 1, 127, -128], dtype=np.int8),
        np.array([0, -1, 1, 32767, -32768], dtype=np.int16),
        np.array([0, -1, 1, 2147483647, -2147483648], dtype=np.int32),
    ]

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    for x in special_values:
        torch_x = torch.tensor(x)
        expect = generate_expect_forward_output(torch_x)

        if mode == 'pynative':
            output = bitwise_not_forward_func(ms.Tensor(x))
        else:
            output = (jit(bitwise_not_forward_func, backend="ms_backend",
                          jit_level="O0"))(ms.Tensor(x))

        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32])
def test_bitwise_not_vmap(mode, batch_size):
    """
    Feature: vmap support for bitwise_not operator.
    Description: test bitwise_not with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input((batch_size, 3, 4), np.int32)
    torch_x = torch.tensor(x)
    expect = torch.bitwise_not(torch_x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    vmap_bitwise_not = vmap(bitwise_not_forward_func, in_axes=0)
    if mode == 'KBK':
        vmap_bitwise_not = jit(vmap_bitwise_not, backend="ms_backend", jit_level="O0")
    output = vmap_bitwise_not(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_bitwise_not_non_contiguous(mode):
    """
    Feature: non-contiguous tensor support for bitwise_not operator.
    Description: test bitwise_not with non-contiguous tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x_base = generate_random_input((3, 4, 5), np.int32)
    ms_x_base = ms.Tensor(x_base)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    torch_x_base = torch.tensor(x_base)
    torch_x = torch.transpose(torch_x_base, 0, 1)
    expect = torch.bitwise_not(torch_x)

    if mode == 'pynative':
        output = bitwise_not_forward_func(ms_x)
    else:
        output = (jit(bitwise_not_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
