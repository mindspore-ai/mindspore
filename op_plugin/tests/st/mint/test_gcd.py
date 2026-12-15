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
# pylint: disable=unused-variable
""" gcd op test case """

import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import mint, vmap
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate random input data for testing"""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """
    Generate input data with special values for operator testing.
    """
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "negative":
        return np.random.randint(-100, -1, shape).astype(dtype)
    if special_type == "mixed":
        x = np.random.randint(-50, 50, shape).astype(dtype)
        # Ensure some zeros for testing
        x.flat[::10] = 0
        return x
    return generate_random_input(shape, dtype)


def gcd_forward_func(x, y):
    """Forward function for mint.gcd"""
    return mint.gcd(x, y)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_gcd_standard(mode):
    """
    Feature: standard forward features.
    Description: test standard cases for gcd.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4)
    x_np = generate_random_input(shape, np.int64)
    y_np = generate_random_input(shape, np.int64)

    x_pt = torch.tensor(x_np)
    y_pt = torch.tensor(y_np)
    expect = torch.gcd(x_pt, y_pt)

    x_ms = ms.Tensor(x_np)
    y_ms = ms.Tensor(y_np)
    output = gcd_forward_func(x_ms, y_ms)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.int16,
    np.int32,
    np.int64
])
def test_gcd_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for gcd operator.
    Description: test gcd with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (3, 3)
    x_np = generate_random_input(shape, dtype)
    y_np = generate_random_input(shape, dtype)

    torch_dtype_map = {
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64
    }
    torch_x = torch.tensor(x_np, dtype=torch_dtype_map.get(dtype, torch.int64))
    torch_y = torch.tensor(y_np, dtype=torch_dtype_map.get(dtype, torch.int64))
    expect = torch.gcd(torch_x, torch_y)

    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    output = gcd_forward_func(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (), (1,), (5,), (3, 4), (2, 3, 4),
    (2, 2, 3, 4), (2, 2, 2, 3, 4), (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4), (2, 1, 2, 1, 2, 2, 3, 4)
])
def test_gcd_dimensions(mode, shape):
    """
    Feature: dimension coverage for gcd operator.
    Description: test gcd with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input(shape, np.int64)
    y_np = generate_random_input(shape, np.int64)

    x_pt = torch.tensor(x_np)
    y_pt = torch.tensor(y_np)
    expect = torch.gcd(x_pt, y_pt)

    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    output = gcd_forward_func(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['zero', 'negative', 'mixed'])
def test_gcd_special_values(mode, special_type):
    """
    Feature: special value handling for gcd operator.
    Description: test gcd with zero, negative and mixed values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4)
    x_np = generate_special_input(shape, np.int64, special_type)
    y_np = generate_random_input(shape, np.int64)

    x_pt = torch.tensor(x_np)
    y_pt = torch.tensor(y_np)
    expect = torch.gcd(x_pt, y_pt)

    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    output = gcd_forward_func(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_gcd_broadcast(mode):
    """
    Feature: broadcast support for gcd operator.
    Description: test gcd with broadcasting tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input((3, 4), np.int64)
    y_np = generate_random_input((1, 4), np.int64)

    x_pt = torch.tensor(x_np)
    y_pt = torch.tensor(y_np)
    expect = torch.gcd(x_pt, y_pt)

    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    output = gcd_forward_func(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_gcd_empty_tensor(mode):
    """
    Feature: empty tensor handling for gcd operator.
    Description: test gcd with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x_np = generate_random_input(shape, np.int64)
        y_np = generate_random_input(shape, np.int64)

        x_pt = torch.tensor(x_np)
        y_pt = torch.tensor(y_np)
        expect = torch.gcd(x_pt, y_pt)

        ms_x = ms.Tensor(x_np)
        ms_y = ms.Tensor(y_np)
        output = gcd_forward_func(ms_x, ms_y)
        assert output.shape == expect.shape
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_gcd_functional_interface(mode):
    """
    Feature: functional interface support for gcd operator.
    Description: test direct call to mint.gcd functional interface.
    Expectation: proper functionality and correct results.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3)
    x_np = generate_random_input(shape, np.int64)
    y_np = generate_random_input(shape, np.int64)

    x_pt = torch.tensor(x_np)
    y_pt = torch.tensor(y_np)
    expect = torch.gcd(x_pt, y_pt)

    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    output = mint.gcd(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_gcd_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu.
    Description: test zero bias between mint.gcd and torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4)
    x_np = generate_random_input(shape, np.int64)
    y_np = generate_random_input(shape, np.int64)

    x_pt = torch.tensor(x_np)
    y_pt = torch.tensor(y_np)
    expect = torch.gcd(x_pt, y_pt)

    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    output = gcd_forward_func(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_gcd_non_contiguous(mode):
    """
    Feature: non-contiguous input support for gcd operator.
    Description: test gcd with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input((2, 3, 4), np.int64)
    y_np = generate_random_input((2, 3, 4), np.int64)

    pt_x_base = torch.tensor(x_np)
    pt_y_base = torch.tensor(y_np)
    pt_x = pt_x_base.transpose(0, 1)
    pt_y = pt_y_base.transpose(0, 1)

    ms_x_base = ms.Tensor(x_np)
    ms_y_base = ms.Tensor(y_np)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    ms_y = mint.transpose(ms_y_base, 0, 1)

    expect = torch.gcd(pt_x, pt_y)
    output = gcd_forward_func(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_gcd_dynamic_shape(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for gcd operator.
    Description: test gcd with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation and shape info is correctly handled.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    base_shapes = [(None, 3), (5, None), (None, None), (2, None, 4)]

    if has_dynamic_rank:
        base_shapes.extend([(None,), (3, None, None, 2)])

    for dynamic_shape in base_shapes:
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(1, 11))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)

        x_np = generate_random_input(concrete_shape, np.int64)
        y_np = generate_random_input(concrete_shape, np.int64)

        x_pt = torch.tensor(x_np)
        y_pt = torch.tensor(y_np)
        expect = torch.gcd(x_pt, y_pt)

        x_ms = ms.tensor(x_np)
        y_ms = ms.tensor(y_np)
        output = gcd_forward_func(x_ms, y_ms)
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)
        assert output.shape == concrete_shape


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_gcd_vmap(mode, batch_size):
    """
    Feature: vmap support for gcd operator.
    Description: test gcd with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input((batch_size, 2, 3), np.int64)
    y_np = generate_random_input((batch_size, 2, 3), np.int64)

    x_pt = torch.tensor(x_np)
    y_pt = torch.tensor(y_np)
    expect = torch.gcd(x_pt, y_pt)

    vmap_gcd = vmap(gcd_forward_func, in_axes=(0, 0))
    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    output = vmap_gcd(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_gcd_large_tensors(mode):
    """
    Feature: Large tensor gcd test
    Description: Test mint.gcd handling of large tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = generate_random_input((100, 50), np.int64)
    y_np = generate_random_input((100, 50), np.int64)

    ms_x = ms.tensor(x_np)
    ms_y = ms.tensor(y_np)
    pt_x = torch.tensor(x_np)
    pt_y = torch.tensor(y_np)

    expect_forward = torch.gcd(pt_x, pt_y)
    ms_forward = gcd_forward_func(ms_x, ms_y)
    allclose_nparray(
        expect_forward.detach().numpy(),
        ms_forward.asnumpy(),
        equal_nan=True)
