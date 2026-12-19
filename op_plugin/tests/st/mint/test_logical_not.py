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
""" logical_not op test case """
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, jit, vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch


np.random.seed(42)


def generate_random_input(shape):
    """Generate test data."""
    return np.random.choice([False, True], shape, [0.5, 0.5])


def generate_expect_forward_output(x):
    """Generate test data."""
    return torch.logical_not(x)


def logical_not_forward_func(x):
    """MindSpore forward function wrapper."""
    return mint.logical_not(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logical_not_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function logical_not.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4))
    expect = generate_expect_forward_output(torch.Tensor(x))

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = logical_not_forward_func(ms_x)
    else:
        output = (jit(logical_not_forward_func, backend="ms_backend",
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
def test_logical_not_dimensions(mode, shape):
    """
    Feature: dimension coverage for logical_not operator.
    Description: test logical_not with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    x = generate_random_input(shape)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)

    if mode == 'pynative':
        output = logical_not_forward_func(ms.Tensor(x))
    else:
        output = (jit(logical_not_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logical_not_empty_tensor(mode):
    """
    Feature: empty tensor support for logical_not operator.
    Description: test logical_not with empty tensors.
    Expectation: results match PyTorch implementation.
    """
    shapes = [(0,), (2, 0), (0, 3, 4)]

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    for shape in shapes:
        x = np.random.choice([False, True], shape, [0.5, 0.5])
        torch_x = torch.tensor(x)
        expect = generate_expect_forward_output(torch_x)

        if mode == 'pynative':
            output = logical_not_forward_func(ms.Tensor(x))
        else:
            output = (jit(logical_not_forward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms.Tensor(x))

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32])
def test_logical_not_vmap(mode, batch_size):
    """
    Feature: vmap support for logical_not operator.
    Description: test logical_not with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input((batch_size, 3, 4))
    torch_x = torch.tensor(x)
    expect = torch.logical_not(torch_x)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    vmap_logical_not = vmap(logical_not_forward_func, in_axes=0)
    if mode == 'KBK':
        vmap_logical_not = jit(vmap_logical_not, backend="ms_backend", jit_level="O0")
    output = vmap_logical_not(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logical_not_non_contiguous(mode):
    """
    Feature: non-contiguous tensor support for logical_not operator.
    Description: test logical_not with non-contiguous tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x_base = generate_random_input((3, 4, 5))
    ms_x_base = ms.Tensor(x_base)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    torch_x_base = torch.tensor(x_base)
    torch_x = torch.transpose(torch_x_base, 0, 1)
    expect = torch.logical_not(torch_x)

    if mode == 'pynative':
        output = logical_not_forward_func(ms_x)
    else:
        output = (jit(logical_not_forward_func, backend="ms_backend",
                      jit_level="O0"))(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                     equal_nan=True)
