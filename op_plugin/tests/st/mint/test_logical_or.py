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
""" logical_or op test case """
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
    return torch.logical_or(x, other)


def logical_or_forward_func(x, other):
    """MindSpore forward function wrapper."""
    return mint.logical_or(x, other)


KBK_LOGICAL_OR_FORWARD = jit(logical_or_forward_func, backend="ms_backend", jit_level="O0")


def logical_or_forward(mode, x, other):
    """Logical_or forward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return logical_or_forward_func(x, other)
    return KBK_LOGICAL_OR_FORWARD(x, other)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logical_or_std(mode):
    """
    Feature: standard forward features.
    Description: test function logical_or.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4))
    other = generate_random_input((2, 3, 4))
    expect = generate_expect_forward_output(torch.Tensor(x), torch.Tensor(other))

    ms_x = ms.Tensor(x)
    ms_other = ms.Tensor(other)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = logical_or_forward(mode, ms_x, ms_other)
    else:
        output = logical_or_forward(mode, ms_x, ms_other)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),                      # 0D
    (1,),                    # 1D
    (2, 3),                  # 2D
    (2, 3, 4),               # 3D
    (2, 2, 3, 4),            # 4D
    (2, 2, 2, 3, 4),         # 5D
    (2, 1, 2, 2, 3, 4),      # 6D
    (1, 2, 1, 2, 2, 3, 4),   # 7D
    (2, 1, 2, 1, 2, 2, 3, 4) # 8D
])
def test_logical_or_dimensions(mode, shape):
    """
    Feature: dimension coverage for logical_or operator.
    Description: test logical_or with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input(shape)
    other = generate_random_input(shape)
    torch_x = torch.tensor(x)
    torch_other = torch.tensor(other)
    expect = generate_expect_forward_output(torch_x, torch_other)

    output = logical_or_forward(mode, ms.Tensor(x), ms.Tensor(other))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape_pair', [
    ((2, 3), (2, 3)),        # Same shape
    ((2, 3), (3,)),          # Broadcast last dim
    ((2, 1, 3), (3,)),       # Broadcast multiple dims
    ((1,), (2, 3)),          # Broadcast scalar-like
    ((2, 3, 4), (4,)),       # 3D with 1D
])
def test_logical_or_broadcast(mode, shape_pair):
    """
    Feature: broadcast support for logical_or operator.
    Description: test logical_or with different shape combinations.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape_a, shape_b = shape_pair
    x = generate_random_input(shape_a)
    other = generate_random_input(shape_b)
    torch_x = torch.tensor(x)
    torch_other = torch.tensor(other)
    expect = generate_expect_forward_output(torch_x, torch_other)

    output = logical_or_forward(mode, ms.Tensor(x), ms.Tensor(other))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logical_or_empty_tensor(mode):
    """
    Feature: empty tensor support for logical_or operator.
    Description: test logical_or with empty tensors.
    Expectation: results match PyTorch implementation.
    """
    shapes = [(0,), (2, 0), (0, 3, 4)]

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    for shape in shapes:
        x = generate_random_input(shape)
        other = generate_random_input(shape)
        torch_x = torch.tensor(x)
        torch_other = torch.tensor(other)
        expect = generate_expect_forward_output(torch_x, torch_other)

        output = logical_or_forward(mode, ms.Tensor(x), ms.Tensor(other))

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_logical_or_vmap(mode, batch_size):
    """
    Feature: vmap support for logical_or operator.
    Description: test logical_or with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    x = generate_random_input((batch_size, 3, 4))
    other = generate_random_input((batch_size, 3, 4))
    torch_x = torch.tensor(x)
    torch_other = torch.tensor(other)
    expect = torch.logical_or(torch_x, torch_other)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        vmap_logical_or = vmap(logical_or_forward_func, in_axes=(0, 0))
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
        vmap_logical_or = vmap(logical_or_forward_func, in_axes=(0, 0))
        vmap_logical_or = jit(vmap_logical_or, backend="ms_backend", jit_level="O0")
    output = vmap_logical_or(ms.Tensor(x), ms.Tensor(other))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_logical_or_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for logical_or operator.
    Description: test logical_or with dynamic dimensions and dynamic rank inputs.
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
        (2, None, 4),
    ]

    if has_dynamic_rank:
        base_shapes.extend([
            (None,),
            (3, None, None, 2),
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
        torch_x = torch.Tensor(x_np)
        torch_other = torch.Tensor(other_np)
        expect_forward = generate_expect_forward_output(torch_x, torch_other)

        x_ms = ms.Tensor(x_np)
        other_ms = ms.Tensor(other_np)
        output_forward = logical_or_forward(mode, x_ms, other_ms)
        allclose_nparray(
            expect_forward.detach().numpy(),
            output_forward.asnumpy(),
            equal_nan=True)
        assert output_forward.shape == concrete_shape, \
            f"Output shape mismatch: expected {concrete_shape}, got {output_forward.shape}"


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logical_or_non_contiguous(mode):
    """
    Feature: non-contiguous input support for logical_or operator.
    Description: test logical_or with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4))
    other = generate_random_input((2, 3, 4))

    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    pt_other_base = torch.tensor(other)
    pt_other = pt_other_base.transpose(0, 1)
    assert not pt_x.is_contiguous()
    assert not pt_other.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    ms_other_base = ms.Tensor(other)
    ms_other = mint.transpose(ms_other_base, 0, 1)
    assert not ms_x.is_contiguous()
    assert not ms_other.is_contiguous()

    expect = generate_expect_forward_output(pt_x, pt_other)
    output = logical_or_forward(mode, ms_x, ms_other)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
