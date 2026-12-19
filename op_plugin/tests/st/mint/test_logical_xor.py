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
""" logical_xor op test case """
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
    """Generate random boolean test data."""
    return np.random.choice([False, True], shape, [0.5, 0.5])


def generate_expect_forward_output(x, other):
    """Generate expected PyTorch output."""
    return torch.logical_xor(x, other)


def logical_xor_forward_func(x, other):
    """MindSpore forward function wrapper."""
    return mint.logical_xor(x, other)


def logical_xor_forward(mode, x, other):
    """LogicalXor forward wrapper."""
    if mode == 'pynative':
        return logical_xor_forward_func(x, other)
    return jit(logical_xor_forward_func, backend="ms_backend", jit_level="O0")(x, other)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logical_xor_std(mode):
    """
    Feature: standard forward features.
    Description: test function logical_xor.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4))
    other = generate_random_input((3, 4))

    expect = generate_expect_forward_output(torch.tensor(x), torch.tensor(other))
    output = logical_xor_forward(mode, ms.Tensor(x), ms.Tensor(other))
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),
    (5,),
    (2, 3),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 2, 2, 3, 4),
    (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4),
    (2, 1, 2, 1, 2, 2, 3, 4),
])
def test_logical_xor_dimensions(mode, shape):
    """
    Feature: dimension coverage for logical_xor operator.
    Description: test logical_xor with different input dimensions (0D-8D).
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input(shape)
    other = generate_random_input(shape)

    expect = generate_expect_forward_output(torch.tensor(x), torch.tensor(other))
    output = logical_xor_forward(mode, ms.Tensor(x), ms.Tensor(other))
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('x_shape,other_shape', [
    ((3, 1), (1, 4)),
    ((5, 1, 4), (1, 3, 4)),
    ((2, 1, 3, 4), (1, 5, 1, 4)),
])
def test_logical_xor_broadcast(mode, x_shape, other_shape):
    """
    Feature: broadcasting support for logical_xor operator.
    Description: test logical_xor with broadcasting.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input(x_shape)
    other = generate_random_input(other_shape)

    expect = generate_expect_forward_output(torch.tensor(x), torch.tensor(other))
    output = logical_xor_forward(mode, ms.Tensor(x), ms.Tensor(other))
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logical_xor_empty_tensor(mode):
    """
    Feature: empty tensor support for logical_xor operator.
    Description: test logical_xor with empty tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    test_cases = [
        ((0,), (0,)),
        ((0, 3), (0, 3)),
        ((2, 0), (2, 0)),
        ((0, 3, 4), (0, 3, 4)),
    ]

    for x_shape, other_shape in test_cases:
        x = generate_random_input(x_shape)
        other = generate_random_input(other_shape)

        expect = generate_expect_forward_output(torch.tensor(x), torch.tensor(other))
        output = logical_xor_forward(mode, ms.Tensor(x), ms.Tensor(other))
        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_logical_xor_vmap(mode, batch_size):
    """
    Feature: vmap support for logical_xor operator.
    Description: test logical_xor with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 3, 4))
    other = generate_random_input((batch_size, 3, 4))

    torch_x = torch.tensor(x)
    torch_other = torch.tensor(other)
    # Use torch.vmap to get expected output for vmap scenario
    result = torch.vmap(torch.logical_xor)(torch_x, torch_other)
    expect = result

    def logical_xor_forward_vmap(x, other):
        """Helper function for vmap."""
        return logical_xor_forward_func(x, other)

    vmap_logical_xor = vmap(
        logical_xor_forward_vmap,
        in_axes=(0, 0),
        out_axes=0,
    )
    if mode == 'KBK':
        vmap_logical_xor = jit(vmap_logical_xor, backend="ms_backend", jit_level="O0")

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)
    output = vmap_logical_xor(ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_logical_xor_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for logical_xor operator.
    Description: test logical_xor with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation and shape info is correctly handled.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    base_shapes = [
        (None, 3),
        (5, None),
        (None, None),
        (2, None, 4)
    ]

    if has_dynamic_rank:
        base_shapes.extend([
            (None,),
            (3, None, None, 2)
        ])

    for dynamic_shape in base_shapes:
        # Generate concrete shape from dynamic shape
        concrete_shape = tuple(
            np.random.randint(1, 11) if dim is None else dim
            for dim in dynamic_shape
        )

        # Forward test
        x_np = generate_random_input(concrete_shape)
        other_np = generate_random_input(concrete_shape)
        torch_x = torch.tensor(x_np)
        torch_other = torch.tensor(other_np)
        expect = generate_expect_forward_output(torch_x, torch_other)

        ms_x = ms.Tensor(x_np)
        ms_other = ms.Tensor(other_np)
        if mode == 'pynative':
            output = logical_xor_forward_func(ms_x, ms_other)
        else:
            output = jit(logical_xor_forward_func, backend="ms_backend",
                         jit_level="O0")(ms_x, ms_other)

        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
        assert output.shape == concrete_shape, \
            f"Output shape mismatch: expected {concrete_shape}, got {output.shape}"


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logical_xor_non_contiguous(mode):
    """
    Feature: non-contiguous input support for logical_xor operator.
    Description: test logical_xor with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4, 5))
    other = generate_random_input((3, 4, 5))

    # Create non-contiguous arrays by transposing
    x_contiguous = np.transpose(x, (1, 0, 2))
    other_contiguous = np.transpose(other, (1, 0, 2))
    assert not x_contiguous.flags.contiguous, "Input is still contiguous"
    assert not other_contiguous.flags.contiguous, "Other is still contiguous"

    pt_x = torch.tensor(x_contiguous)
    pt_other = torch.tensor(other_contiguous)
    expect = generate_expect_forward_output(pt_x, pt_other)

    ms_x = ms.Tensor(x_contiguous)
    ms_other = ms.Tensor(other_contiguous)
    output = logical_xor_forward(mode, ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
