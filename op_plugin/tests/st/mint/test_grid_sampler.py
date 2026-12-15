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

"""grid_sampler op test case"""
# pylint: disable=unused-variable
import platform

import torch
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate test data for input tensor."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_random_grid(shape, dtype):
    """Generate test data for grid tensor (normalized coordinates in [-1, 1])."""
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate gradient tensor filled with ones."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(
        input_tensor,
        grid,
        mode,
        padding_mode,
        align_corners):
    """Generate expected output using PyTorch."""
    return torch.nn.functional.grid_sample(
        input_tensor,
        grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners)


def generate_expect_backward_output(
        input_tensor,
        grid,
        grad,
        mode,
        padding_mode,
        align_corners):
    """Generate expected gradient using PyTorch."""
    input_tensor.requires_grad = True
    grid.requires_grad = True
    out = torch.nn.functional.grid_sample(
        input_tensor,
        grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners)
    out.backward(grad)
    return input_tensor.grad, grid.grad


def is_macos_arm64():
    """Return whether the current host is macOS ARM64."""
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def grid_sampler_forward_func(
        input_tensor,
        grid,
        mode='bilinear',
        padding_mode='zeros',
        align_corners=False):
    """MindSpore forward function wrapper."""
    return mint.nn.functional.grid_sample(
        input_tensor,
        grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners)


def grid_sampler_backward_func(
        input_tensor,
        grid,
        mode='bilinear',
        padding_mode='zeros',
        align_corners=False):
    """MindSpore backward function wrapper."""
    def forward_fn(inp, grd):
        return mint.nn.functional.grid_sample(
            inp,
            grd,
            mode=mode,
            padding_mode=padding_mode,
            align_corners=align_corners)
    return ops.grad(forward_fn, (0, 1))(input_tensor, grid)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_grid_sampler_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function grid_sample.
    Expectation: expect correct result.
    """
    # 4D input (2D grid_sample)
    input_x = generate_random_input((2, 3, 4, 4), np.float32)
    grid = generate_random_grid((2, 5, 5, 2), np.float32)

    torch_input = torch.Tensor(input_x)
    torch_grid = torch.Tensor(grid)
    expect = generate_expect_forward_output(
        torch_input, torch_grid, 'bilinear', 'zeros', False)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_grid = generate_expect_backward_output(torch.Tensor(
        input_x), torch.Tensor(grid), torch.Tensor(grad), 'bilinear', 'zeros', False)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = grid_sampler_forward_func(ms.Tensor(input_x), ms.Tensor(grid))
        output_grad_input, output_grad_grid = grid_sampler_backward_func(
            ms.Tensor(input_x), ms.Tensor(grid))
    else:
        output = (jit(grid_sampler_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(input_x), ms.Tensor(grid))
        output_grad_input, output_grad_grid = (
            jit(
                grid_sampler_backward_func, backend="ms_backend", jit_level="O0"))(
            ms.Tensor(input_x), ms.Tensor(grid))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad_input.detach().numpy(),
        output_grad_input.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_grid.detach().numpy(),
        output_grad_grid.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_grid_sampler_different_dtypes(mode, dtype):
    """
    Feature: Grid sampler test with different data types
    Description: Test mint.nn.functional.grid_sample handling of different data types
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    input_x = generate_random_input((2, 3, 4, 4), dtype)
    grid = generate_random_grid((2, 5, 5, 2), dtype)

    torch_dtype_map = {
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_input = torch.tensor(
        input_x, dtype=torch_dtype_map.get(
            dtype, torch.float32))
    torch_grid = torch.tensor(
        grid, dtype=torch_dtype_map.get(
            dtype, torch.float32))
    expect = generate_expect_forward_output(
        torch_input, torch_grid, 'bilinear', 'zeros', False)

    ms_input = ms.Tensor(input_x)
    ms_grid = ms.Tensor(grid)
    output = grid_sampler_forward_func(ms_input, ms_grid)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_grid = generate_expect_backward_output(
        torch_input, torch_grid, torch.tensor(grad), 'bilinear', 'zeros', False
    )
    output_grad_input, output_grad_grid = grid_sampler_backward_func(
        ms_input, ms_grid)
    allclose_nparray(
        expect_grad_input.detach().numpy(),
        output_grad_input.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_grid.detach().numpy(),
        output_grad_grid.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('interp_mode', ['bilinear', 'nearest'])
def test_grid_sampler_interpolation_modes(mode, interp_mode):
    """
    Feature: Grid sampler test with different interpolation modes
    Description: Test mint.nn.functional.grid_sample with bilinear and nearest modes
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    input_x = generate_random_input((2, 3, 4, 4), np.float32)
    grid = generate_random_grid((2, 5, 5, 2), np.float32)

    torch_input = torch.Tensor(input_x)
    torch_grid = torch.Tensor(grid)
    expect = generate_expect_forward_output(
        torch_input, torch_grid, interp_mode, 'zeros', False)

    ms_input = ms.Tensor(input_x)
    ms_grid = ms.Tensor(grid)
    output = grid_sampler_forward_func(ms_input, ms_grid, mode=interp_mode)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_grid = generate_expect_backward_output(
        torch_input, torch_grid, torch.Tensor(grad), interp_mode, 'zeros', False)
    output_grad_input, output_grad_grid = grid_sampler_backward_func(
        ms_input, ms_grid, mode=interp_mode
    )
    allclose_nparray(
        expect_grad_input.detach().numpy(),
        output_grad_input.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_grid.detach().numpy(),
        output_grad_grid.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('pad_mode', ['zeros', 'border', 'reflection'])
def test_grid_sampler_padding_modes(mode, pad_mode):
    """
    Feature: Grid sampler test with different padding modes
    Description: Test mint.nn.functional.grid_sample with zeros, border, and reflection padding
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    input_x = generate_random_input((2, 3, 4, 4), np.float32)
    # Generate grid with some out-of-bound values to test padding
    grid = generate_random_grid((2, 5, 5, 2), np.float32) * 1.5

    torch_input = torch.Tensor(input_x)
    torch_grid = torch.Tensor(grid)
    expect = generate_expect_forward_output(
        torch_input, torch_grid, 'bilinear', pad_mode, False)

    ms_input = ms.Tensor(input_x)
    ms_grid = ms.Tensor(grid)
    output = grid_sampler_forward_func(
        ms_input, ms_grid, padding_mode=pad_mode)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_grid = generate_expect_backward_output(
        torch_input, torch_grid, torch.Tensor(grad), 'bilinear', pad_mode, False)
    output_grad_input, output_grad_grid = grid_sampler_backward_func(
        ms_input, ms_grid, padding_mode=pad_mode
    )
    allclose_nparray(
        expect_grad_input.detach().numpy(),
        output_grad_input.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_grid.detach().numpy(),
        output_grad_grid.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('align_corners', [True, False])
def test_grid_sampler_align_corners(mode, align_corners):
    """
    Feature: Grid sampler test with align_corners parameter
    Description: Test mint.nn.functional.grid_sample with align_corners True/False
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    input_x = generate_random_input((2, 3, 4, 4), np.float32)
    grid = generate_random_grid((2, 5, 5, 2), np.float32)

    torch_input = torch.Tensor(input_x)
    torch_grid = torch.Tensor(grid)
    expect = generate_expect_forward_output(
        torch_input, torch_grid, 'bilinear', 'zeros', align_corners)

    ms_input = ms.Tensor(input_x)
    ms_grid = ms.Tensor(grid)
    output = grid_sampler_forward_func(
        ms_input, ms_grid, align_corners=align_corners)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_grid = generate_expect_backward_output(
        torch_input, torch_grid, torch.Tensor(grad), 'bilinear', 'zeros', align_corners)
    output_grad_input, output_grad_grid = grid_sampler_backward_func(
        ms_input, ms_grid, align_corners=align_corners
    )
    allclose_nparray(
        expect_grad_input.detach().numpy(),
        output_grad_input.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_grid.detach().numpy(),
        output_grad_grid.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_grid_sampler_3d(mode):
    """
    Feature: 3D grid sampler test
    Description: Test mint.nn.functional.grid_sample with 5D input (3D spatial)
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # 5D input (batch, channel, depth, height, width)
    input_x = generate_random_input((2, 3, 4, 4, 4), np.float32)
    # 5D grid (batch, out_depth, out_height, out_width, 3)
    grid = generate_random_grid((2, 3, 3, 3, 3), np.float32)

    torch_input = torch.Tensor(input_x)
    torch_grid = torch.Tensor(grid)
    expect = generate_expect_forward_output(
        torch_input, torch_grid, 'bilinear', 'zeros', False)

    ms_input = ms.Tensor(input_x)
    ms_grid = ms.Tensor(grid)
    output = grid_sampler_forward_func(ms_input, ms_grid)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_grid = generate_expect_backward_output(
        torch_input, torch_grid, torch.Tensor(grad), 'bilinear', 'zeros', False
    )
    output_grad_input, output_grad_grid = grid_sampler_backward_func(
        ms_input, ms_grid)
    allclose_nparray(
        expect_grad_input.detach().numpy(),
        output_grad_input.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_grid.detach().numpy(),
        output_grad_grid.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape_config', [
    # (input_shape, grid_shape)
    ((1, 1, 2, 2), (1, 2, 2, 2)),  # Minimal size
    ((2, 3, 8, 8), (2, 4, 4, 2)),  # Small size
    ((2, 3, 16, 16), (2, 8, 8, 2)),  # Medium size
    ((1, 1, 32, 32), (1, 16, 16, 2)),  # Larger size
])
def test_grid_sampler_dimensions_2d(mode, shape_config):
    """
    Feature: dimension coverage for 2D grid_sampler operator.
    Description: test grid_sample with various 2D input sizes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    input_shape, grid_shape = shape_config
    input_x = generate_random_input(input_shape, np.float32)
    grid = generate_random_grid(grid_shape, np.float32)

    torch_input = torch.Tensor(input_x)
    torch_grid = torch.Tensor(grid)
    expect = generate_expect_forward_output(
        torch_input, torch_grid, 'bilinear', 'zeros', False)

    ms_input = ms.Tensor(input_x)
    ms_grid = ms.Tensor(grid)
    output = grid_sampler_forward_func(ms_input, ms_grid)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_grid = generate_expect_backward_output(
        torch_input, torch_grid, torch.Tensor(grad), 'bilinear', 'zeros', False
    )
    output_grad_input, output_grad_grid = grid_sampler_backward_func(
        ms_input, ms_grid)
    allclose_nparray(
        expect_grad_input.detach().numpy(),
        output_grad_input.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_grid.detach().numpy(),
        output_grad_grid.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape_config', [
    # (input_shape, grid_shape)
    ((1, 1, 2, 2, 2), (1, 2, 2, 2, 3)),  # Minimal 3D
    ((2, 3, 4, 4, 4), (2, 3, 3, 3, 3)),  # Small 3D
    ((1, 2, 8, 8, 8), (1, 4, 4, 4, 3)),  # Medium 3D
])
def test_grid_sampler_dimensions_3d(mode, shape_config):
    """
    Feature: dimension coverage for 3D grid_sampler operator.
    Description: test grid_sample with various 3D input sizes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    input_shape, grid_shape = shape_config
    input_x = generate_random_input(input_shape, np.float32)
    grid = generate_random_grid(grid_shape, np.float32)

    torch_input = torch.Tensor(input_x)
    torch_grid = torch.Tensor(grid)
    expect = generate_expect_forward_output(
        torch_input, torch_grid, 'bilinear', 'zeros', False)

    ms_input = ms.Tensor(input_x)
    ms_grid = ms.Tensor(grid)
    output = grid_sampler_forward_func(ms_input, ms_grid)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_grid = generate_expect_backward_output(
        torch_input, torch_grid, torch.Tensor(grad), 'bilinear', 'zeros', False
    )
    output_grad_input, output_grad_grid = grid_sampler_backward_func(
        ms_input, ms_grid)
    allclose_nparray(
        expect_grad_input.detach().numpy(),
        output_grad_input.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_grid.detach().numpy(),
        output_grad_grid.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_grid_sampler_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.nn.functional.grid_sample functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    input_x = generate_random_input((2, 3, 4, 4), dtype)
    grid = generate_random_grid((2, 5, 5, 2), dtype)

    ms_input = ms.tensor(input_x)
    ms_grid = ms.tensor(grid)
    pt_input = torch.tensor(input_x)
    pt_grid = torch.tensor(grid)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = mint.nn.functional.grid_sample(ms_input, ms_grid)
    expect = generate_expect_forward_output(
        pt_input, pt_grid, 'bilinear', 'zeros', False)
    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_grid_sampler_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.nn.functional.grid_sample and torch_cpu computation results
    Expectation: Expect complete consistency with torch_cpu results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    input_x = generate_random_input((2, 3, 4, 4), np.float32)
    grid = generate_random_grid((2, 5, 5, 2), np.float32)

    torch_input = torch.tensor(input_x)
    torch_grid = torch.tensor(grid)
    expect = generate_expect_forward_output(
        torch_input, torch_grid, 'bilinear', 'zeros', False)

    ms_input = ms.Tensor(input_x)
    ms_grid = ms.Tensor(grid)
    output = grid_sampler_forward_func(ms_input, ms_grid)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad_input, expect_grad_grid = generate_expect_backward_output(
        torch_input, torch_grid, torch.tensor(grad), 'bilinear', 'zeros', False
    )
    output_grad_input, output_grad_grid = grid_sampler_backward_func(
        ms_input, ms_grid)
    allclose_nparray(
        expect_grad_input.detach().numpy(),
        output_grad_input.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_grid.detach().numpy(),
        output_grad_grid.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_grid_sampler_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.nn.functional.grid_sample backward propagation is single operator implementation
    Expectation: Expect correct results
    """
    input_x = generate_random_input((2, 3, 4, 4), np.float32)
    grid = generate_random_grid((2, 5, 5, 2), np.float32)

    torch_input = torch.Tensor(input_x)
    torch_grid = torch.Tensor(grid)
    expect = generate_expect_forward_output(
        torch_input, torch_grid, 'bilinear', 'zeros', False)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_grid = generate_expect_backward_output(torch.Tensor(
        input_x), torch.Tensor(grid), torch.Tensor(grad), 'bilinear', 'zeros', False)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = grid_sampler_forward_func(ms.Tensor(input_x), ms.Tensor(grid))
        output_grad_input, output_grad_grid = grid_sampler_backward_func(
            ms.Tensor(input_x), ms.Tensor(grid))
    else:
        output = (jit(grid_sampler_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(input_x), ms.Tensor(grid))
        output_grad_input, output_grad_grid = (
            jit(
                grid_sampler_backward_func, backend="ms_backend", jit_level="O0"))(
            ms.Tensor(input_x), ms.Tensor(grid))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad_input.detach().numpy(),
        output_grad_input.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_grid.detach().numpy(),
        output_grad_grid.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_grid_sampler_boundary_values(mode):
    """
    Feature: Boundary value test for grid_sampler operator.
    Description: test grid_sample with grid values at boundaries [-1, 1].
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    input_x = generate_random_input((2, 3, 4, 4), np.float32)
    # Grid with exact boundary values
    grid = np.array([
        [[[-1.0, -1.0], [0.0, -1.0], [1.0, -1.0]],
         [[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]],
         [[-1.0, 1.0], [0.0, 1.0], [1.0, 1.0]]],
        [[[-1.0, -1.0], [0.0, -1.0], [1.0, -1.0]],
         [[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]],
         [[-1.0, 1.0], [0.0, 1.0], [1.0, 1.0]]]
    ], dtype=np.float32)

    torch_input = torch.Tensor(input_x)
    torch_grid = torch.Tensor(grid)
    expect = generate_expect_forward_output(
        torch_input, torch_grid, 'bilinear', 'zeros', False)

    ms_input = ms.Tensor(input_x)
    ms_grid = ms.Tensor(grid)
    output = grid_sampler_forward_func(ms_input, ms_grid)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_grid_sampler_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for grid_sampler operator.
    Description: test grid_sample with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation and shape info is correctly handled.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Dynamic shape configurations for 2D grid_sample (4D input)
    base_configs = [
        ((None, 3, 4, 4), (None, 5, 5, 2)),  # Dynamic batch
        ((2, None, 4, 4), (2, 5, 5, 2)),     # Dynamic channel
        ((2, 3, None, 4), (2, None, 5, 2)),  # Dynamic height
        ((2, 3, 4, None), (2, 5, None, 2)),  # Dynamic width
    ]

    if has_dynamic_rank:
        base_configs.extend([
            ((None, None, 4, 4), (None, None, 5, 2)),  # Multiple dynamic dims
        ])

    for input_dyn_shape, grid_dyn_shape in base_configs:
        # Generate concrete shapes
        input_concrete_shape = tuple(
            np.random.randint(1, 9) if dim is None else dim
            for dim in input_dyn_shape
        )
        grid_concrete_shape = tuple(
            input_concrete_shape[0] if i == 0 and dim is None
            else (np.random.randint(2, 9) if dim is None else dim)
            for i, dim in enumerate(grid_dyn_shape)
        )

        # Test with random input
        input_np = generate_random_input(input_concrete_shape, np.float32)
        grid_np = generate_random_grid(grid_concrete_shape, np.float32)

        input_torch = torch.Tensor(input_np)
        grid_torch = torch.Tensor(grid_np)
        input_ms = ms.Tensor(input_np)
        grid_ms = ms.Tensor(grid_np)

        # Forward test
        expect_forward = generate_expect_forward_output(
            input_torch, grid_torch, 'bilinear', 'zeros', False)
        output_forward = grid_sampler_forward_func(input_ms, grid_ms)
        allclose_nparray(
            expect_forward.detach().numpy(),
            output_forward.asnumpy(),
            equal_nan=True)

        expected_output_shape = (
            input_concrete_shape[0],
            input_concrete_shape[1],
            grid_concrete_shape[1],
            grid_concrete_shape[2])
        assert output_forward.shape == expected_output_shape, \
            f"Output shape mismatch: expected {expected_output_shape}, got {output_forward.shape}"

        # Backward test
        grad_np = generate_ones_grad(expect_forward.shape, np.float32)
        expect_grad_input, expect_grad_grid = generate_expect_backward_output(
            input_torch, grid_torch, torch.Tensor(grad_np), 'bilinear', 'zeros', False)
        output_grad_input, output_grad_grid = grid_sampler_backward_func(
            input_ms, grid_ms)
        allclose_nparray(
            expect_grad_input.detach().numpy(),
            output_grad_input.asnumpy(),
            equal_nan=True)
        allclose_nparray(
            expect_grad_grid.detach().numpy(),
            output_grad_grid.asnumpy(),
            equal_nan=True)
        assert output_grad_input.shape == input_concrete_shape
        assert output_grad_grid.shape == grid_concrete_shape


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type',
                         ['inf', 'nan', 'zero', 'out_of_bound'])
def test_grid_sampler_special_values(mode, special_type):
    """
    Feature: special value handling for grid_sampler operator.
    Description: test grid_sample with inf, nan, zero, and out-of-bound grid values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    if special_type == 'inf' and is_macos_arm64():
        pytest.skip("PyTorch 2.7.1 grid_sample segfaults with inf grid on macOS ARM64")

    input_x = generate_random_input((2, 3, 4, 4), np.float32)

    # Generate grid with special values
    if special_type == 'inf':
        grid = generate_random_grid((2, 5, 5, 2), np.float32)
        grid[0, 0, 0, 0] = np.inf
        grid[0, 1, 1, 1] = -np.inf
    elif special_type == 'nan':
        grid = generate_random_grid((2, 5, 5, 2), np.float32)
        grid[0, 0, 0, 0] = np.nan
        grid[0, 2, 2, 1] = np.nan
    elif special_type == 'zero':
        grid = np.zeros((2, 5, 5, 2), dtype=np.float32)
    elif special_type == 'out_of_bound':
        # Grid values significantly outside [-1, 1]
        grid = generate_random_grid((2, 5, 5, 2), np.float32) * 3.0
    else:
        grid = generate_random_grid((2, 5, 5, 2), np.float32)

    torch_input = torch.Tensor(input_x)
    torch_grid = torch.Tensor(grid)
    expect = generate_expect_forward_output(
        torch_input, torch_grid, 'bilinear', 'zeros', False)

    ms_input = ms.Tensor(input_x)
    ms_grid = ms.Tensor(grid)
    output = grid_sampler_forward_func(ms_input, ms_grid)

    tol = 1e-6 if special_type in ('nan', 'out_of_bound') else 0
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=tol, atol=tol, equal_nan=True)

    # Test backward
    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_input, expect_grad_grid = generate_expect_backward_output(
        torch_input, torch_grid, torch.Tensor(grad), 'bilinear', 'zeros', False
    )
    output_grad_input, output_grad_grid = grid_sampler_backward_func(
        ms_input, ms_grid)
    allclose_nparray(
        expect_grad_input.detach().numpy(),
        output_grad_input.asnumpy(),
        rtol=tol,
        atol=tol,
        equal_nan=True)
    allclose_nparray(
        expect_grad_grid.detach().numpy(),
        output_grad_grid.asnumpy(),
        rtol=tol,
        atol=tol,
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_grid_sampler_non_contiguous(mode):
    """
    Feature: non-contiguous input support for grid_sampler operator.
    Description: test grid_sample with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    input_x = generate_random_input((2, 3, 4, 4), dtype)
    grid = generate_random_grid((2, 5, 5, 2), dtype)

    # Create non-contiguous tensors by transposing
    pt_input_base = torch.tensor(input_x)
    # Transpose channel and height dims
    pt_input = pt_input_base.transpose(1, 2)
    assert not pt_input.is_contiguous(), "PyTorch tensor is still contiguous"

    pt_grid = torch.tensor(grid)

    ms_input_base = ms.Tensor(input_x)
    ms_input = mint.transpose(ms_input_base, 1, 2)
    assert not ms_input.is_contiguous(), "MindSpore tensor is still contiguous"

    ms_grid = ms.Tensor(grid)

    # Forward test
    expect = generate_expect_forward_output(
        pt_input, pt_grid, 'bilinear', 'zeros', False)
    output = grid_sampler_forward_func(ms_input, ms_grid)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Backward test
    grad = np.ones(expect.shape, dtype=expect.numpy().dtype)
    expect_grad_input, expect_grad_grid = generate_expect_backward_output(
        pt_input, pt_grid, torch.tensor(grad), 'bilinear', 'zeros', False
    )
    output_grad_input, output_grad_grid = grid_sampler_backward_func(
        ms_input, ms_grid)
    allclose_nparray(
        expect_grad_input.detach().numpy(),
        output_grad_input.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_grid.detach().numpy(),
        output_grad_grid.asnumpy(),
        equal_nan=True)
