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
""" polar op test case """
# pylint: disable=unused-variable
# pylint: disable=W0622
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, vmap, context, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward
import torch


# Set fixed random seed for reproducibility
np.random.seed(42)

ATOL_POLAR_NON_CONTIGUOUS_GRAD_ABS = 1e-7


def generate_random_abs(shape, dtype):
    """Generate random non-negative values for abs parameter."""
    return np.random.uniform(0.1, 2.0, shape).astype(dtype)


def generate_random_angle(shape, dtype):
    """Generate random angle values."""
    return np.random.uniform(-np.pi, np.pi, shape).astype(dtype)


def generate_special_abs(shape, dtype, special_type):
    """Generate special abs values."""
    if special_type == "inf":
        abs_data = np.ones(shape, dtype=dtype)
        abs_data[0] = np.inf
        abs_data[-1] = np.inf
        return abs_data
    if special_type == "nan":
        abs_data = np.ones(shape, dtype=dtype)
        abs_data[0] = np.nan
        return abs_data
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(1e-9, 1e-6, shape).astype(dtype)
    return generate_random_abs(shape, dtype)


def generate_special_angle(shape, dtype, special_type):
    """Generate special angle values."""
    if special_type == "inf":
        angle_data = np.ones(shape, dtype=dtype)
        angle_data[0] = np.inf
        angle_data[-1] = -np.inf
        return angle_data
    if special_type == "nan":
        angle_data = np.ones(shape, dtype=dtype)
        angle_data[0] = np.nan
        return angle_data
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_random_angle(shape, dtype)


def generate_expect_forward_output(abs_tensor, angle_tensor):
    """Generate expected forward output using torch."""
    return torch.polar(abs_tensor, angle_tensor)


def generate_expect_backward_output(abs_tensor, angle_tensor, grad):
    """Generate expected backward output using torch."""
    abs_tensor.requires_grad = True
    angle_tensor.requires_grad = True
    out = torch.polar(abs_tensor, angle_tensor)
    out.backward(grad)
    dabs = abs_tensor.grad
    dangle = angle_tensor.grad
    return dabs, dangle


def polar_forward_func(abs_tensor, angle_tensor):
    """Forward function for polar operator."""
    return mint.polar(abs_tensor, angle_tensor)


def polar_backward_func(abs_tensor, angle_tensor):
    """Backward function for polar operator."""
    return ops.grad(polar_forward_func, (0, 1))(abs_tensor, angle_tensor)


KBK_POLAR_FORWARD = jit(polar_forward_func, backend="ms_backend", jit_level="O0")
KBK_POLAR_BACKWARD = jit(polar_backward_func, backend="ms_backend", jit_level="O0")


def polar_forward(mode, abs_tensor, angle_tensor):
    """Polar forward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return polar_forward_func(abs_tensor, angle_tensor)
    return KBK_POLAR_FORWARD(abs_tensor, angle_tensor)


def polar_backward(mode, abs_tensor, angle_tensor):
    """Polar backward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return polar_backward_func(abs_tensor, angle_tensor)
    return KBK_POLAR_BACKWARD(abs_tensor, angle_tensor)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_polar_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test standard cases for polar.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    abs_data = generate_random_abs((2, 3, 4), np.float32)
    angle_data = generate_random_angle((2, 3, 4), np.float32)
    abs_tensor = torch.Tensor(abs_data)
    angle_tensor = torch.Tensor(angle_data)
    expect = generate_expect_forward_output(abs_tensor, angle_tensor)

    # Generate grad with complex dtype matching output dtype
    grad = torch.ones_like(expect)
    expect_grad_abs, expect_grad_angle = generate_expect_backward_output(
        torch.Tensor(abs_data), torch.Tensor(angle_data), grad)

    output = polar_forward(mode, ms.Tensor(abs_data), ms.Tensor(angle_data))
    output_grad_abs, output_grad_angle = polar_backward(
        mode,
        ms.Tensor(abs_data), ms.Tensor(angle_data))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_abs.detach().numpy(),
                     output_grad_abs.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_angle.detach().numpy(),
                     output_grad_angle.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_polar_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for polar operator.
    Description: test polar with various dtypes supported by MindSpore.
    Expectation: results match PyTorch with appropriate precision.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    abs_data = generate_random_abs((3, 3), dtype)
    angle_data = generate_random_angle((3, 3), dtype)

    torch_dtype_map = {
        np.float32: torch.float32,
        np.float64: torch.float64
    }
    torch_abs = torch.tensor(
        abs_data, dtype=torch_dtype_map.get(dtype, torch.float32))
    torch_angle = torch.tensor(
        angle_data, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_abs, torch_angle)

    ms_abs = ms.Tensor(abs_data)
    ms_angle = ms.Tensor(angle_data)
    output = polar_forward(mode, ms_abs, ms_angle)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward only for float types
    if needs_backward(dtype):
        grad = torch.ones_like(expect)
        expect_grad_abs, expect_grad_angle = generate_expect_backward_output(
            torch_abs, torch_angle, grad)
        output_grad_abs, output_grad_angle = polar_backward(
            mode,
            ms_abs, ms_angle)
        allclose_nparray(expect_grad_abs.detach().numpy(),
                         output_grad_abs.asnumpy(), equal_nan=True)
        allclose_nparray(expect_grad_angle.detach().numpy(),
                         output_grad_angle.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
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
    (2, 1, 2, 1, 2, 2, 3, 4)  # 8D
])
def test_polar_dimensions(mode, shape):
    """
    Feature: dimension coverage for polar operator.
    Description: test polar with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    abs_data = generate_random_abs(shape, dtype)
    angle_data = generate_random_angle(shape, dtype)

    torch_abs = torch.tensor(abs_data, dtype=torch.float32)
    torch_angle = torch.tensor(angle_data, dtype=torch.float32)
    expect = generate_expect_forward_output(torch_abs, torch_angle)

    grad = torch.ones_like(expect)
    expect_grad_abs, expect_grad_angle = generate_expect_backward_output(
        torch_abs, torch_angle, grad)

    ms_abs = ms.Tensor(abs_data, dtype=ms.float32)
    ms_angle = ms.Tensor(angle_data, dtype=ms.float32)
    output = polar_forward(mode, ms_abs, ms_angle)
    output_grad_abs, output_grad_angle = polar_backward(mode, ms_abs, ms_angle)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_abs.detach().numpy(),
                     output_grad_abs.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_angle.detach().numpy(),
                     output_grad_angle.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type',
                         ['inf', 'nan', 'zero', 'large', 'small'])
def test_polar_special_values(mode, special_type):
    """
    Feature: special value handling for polar operator.
    Description: test polar with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    abs_data = generate_special_abs((2, 3, 4), dtype, special_type)
    angle_data = generate_special_angle((2, 3, 4), dtype, special_type)

    torch_abs = torch.Tensor(abs_data)
    torch_angle = torch.Tensor(angle_data)
    expect = generate_expect_forward_output(torch_abs, torch_angle)

    grad = torch.ones_like(expect)
    expect_grad_abs, expect_grad_angle = generate_expect_backward_output(
        torch_abs, torch_angle, grad)

    ms_abs = ms.Tensor(abs_data)
    ms_angle = ms.Tensor(angle_data)
    output = polar_forward(mode, ms_abs, ms_angle)
    output_grad_abs, output_grad_angle = polar_backward(mode, ms_abs, ms_angle)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_abs.detach().numpy(),
                     output_grad_abs.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_angle.detach().numpy(),
                     output_grad_angle.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_polar_empty_tensor(mode):
    """
    Feature: empty tensor handling for polar operator.
    Description: test polar forward with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test empty tensors - forward only
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        abs_data = generate_random_abs(shape, np.float32)
        angle_data = generate_random_angle(shape, np.float32)

        torch_abs = torch.Tensor(abs_data)
        torch_angle = torch.Tensor(angle_data)
        expect = generate_expect_forward_output(torch_abs, torch_angle)

        ms_abs = ms.Tensor(abs_data)
        ms_angle = ms.Tensor(angle_data)
        output = polar_forward(mode, ms_abs, ms_angle)

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy(),
                         equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16])
def test_polar_vmap(mode, batch_size):
    """
    Feature: vmap support for polar operator.
    Description: test polar with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Prepare batch data (batch_size, 2, 3)
    abs_data = generate_random_abs((batch_size, 2, 3), np.float32)
    angle_data = generate_random_angle((batch_size, 2, 3), np.float32)

    torch_abs = torch.tensor(abs_data)
    torch_angle = torch.tensor(angle_data)
    expect = generate_expect_forward_output(torch_abs, torch_angle)

    # Use vmap for batch processing
    vmap_polar = vmap(polar_forward_func, in_axes=(0, 0))
    if mode == 'KBK':
        vmap_polar = jit(vmap_polar, backend="ms_backend", jit_level="O0")
    ms_abs = ms.Tensor(abs_data)
    ms_angle = ms.Tensor(angle_data)
    output = vmap_polar(ms_abs, ms_angle)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward propagation
    grad = torch.ones_like(expect)
    expect_grad_abs, expect_grad_angle = generate_expect_backward_output(
        torch_abs, torch_angle, grad)

    def forward_fn(abs_t, angle_t):
        """Helper function."""
        return vmap_polar(abs_t, angle_t).sum()

    def vmap_polar_grad(abs_t, angle_t):
        """Helper function."""
        return ops.grad(forward_fn, (0, 1))(abs_t, angle_t)

    output_grad_abs, output_grad_angle = vmap_polar_grad(ms_abs, ms_angle)
    allclose_nparray(expect_grad_abs.detach().numpy(),
                     output_grad_abs.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad_angle.detach().numpy(),
                     output_grad_angle.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_polar_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for polar operator.
    Description: test polar with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation and shape info correct.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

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
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(1, 11))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)

        abs_np = generate_random_abs(concrete_shape, np.float32)
        angle_np = generate_random_angle(concrete_shape, np.float32)

        abs_torch = torch.Tensor(abs_np)
        angle_torch = torch.Tensor(angle_np)
        expect_forward = generate_expect_forward_output(abs_torch, angle_torch)

        abs_ms = ms.Tensor(abs_np)
        angle_ms = ms.Tensor(angle_np)
        output_forward = polar_forward(mode, abs_ms, angle_ms)

        allclose_nparray(expect_forward.detach().numpy(),
                         output_forward.asnumpy(), equal_nan=True)
        assert output_forward.shape == concrete_shape, \
            f"Output shape mismatch: expected {concrete_shape}, " \
            f"got {output_forward.shape}"

        grad = torch.ones_like(expect_forward)
        expect_backward_abs, expect_backward_angle = \
            generate_expect_backward_output(abs_torch, angle_torch, grad)
        output_backward_abs, output_backward_angle = polar_backward(
            mode,
            abs_ms, angle_ms)

        allclose_nparray(expect_backward_abs.detach().numpy(),
                         output_backward_abs.asnumpy(), equal_nan=True)
        allclose_nparray(expect_backward_angle.detach().numpy(),
                         output_backward_angle.asnumpy(), equal_nan=True)

    # Test special values with dynamic shape
    special_types = ["inf", "nan", "zero", "large", "small"]
    for special_type in special_types:
        concrete_shape = (np.random.randint(1, 11),)
        abs_np = generate_special_abs(concrete_shape, np.float32, special_type)
        angle_np = generate_special_angle(concrete_shape, np.float32,
                                          special_type)

        abs_torch = torch.Tensor(abs_np)
        angle_torch = torch.Tensor(angle_np)
        expect_forward = generate_expect_forward_output(abs_torch, angle_torch)

        abs_ms = ms.Tensor(abs_np)
        angle_ms = ms.Tensor(angle_np)
        output_forward = polar_forward(mode, abs_ms, angle_ms)

        allclose_nparray(expect_forward.detach().numpy(),
                         output_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_polar_non_contiguous(mode):
    """
    Feature: non-contiguous input support for polar operator.
    Description: test polar with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    abs_data = generate_random_abs((2, 3, 4), dtype)
    angle_data = generate_random_angle((2, 3, 4), dtype)

    pt_abs_base = torch.tensor(abs_data)
    pt_abs = pt_abs_base.transpose(0, 1)
    assert not pt_abs.is_contiguous()

    pt_angle_base = torch.tensor(angle_data)
    pt_angle = pt_angle_base.transpose(0, 1)
    assert not pt_angle.is_contiguous()

    ms_abs_base = ms.Tensor(abs_data)
    ms_abs = mint.transpose(ms_abs_base, 0, 1)
    assert not ms_abs.is_contiguous()

    ms_angle_base = ms.Tensor(angle_data)
    ms_angle = mint.transpose(ms_angle_base, 0, 1)
    assert not ms_angle.is_contiguous()

    expect = generate_expect_forward_output(pt_abs, pt_angle)

    output = polar_forward(mode, ms_abs, ms_angle)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Non-contiguous input backward test
    grad = torch.ones_like(expect)
    expect_grad_abs, expect_grad_angle = generate_expect_backward_output(
        pt_abs, pt_angle, grad)
    output_grad_abs, output_grad_angle = polar_backward(mode, ms_abs, ms_angle)
    # For transpose-view inputs, MindSpore materializes the non-contiguous
    # layout differently from PyTorch before evaluating the float32 polar
    # backward formula. The result is numerically equivalent, but grad_abs can
    # differ by 1 ULP on this path in both pynative and KBK modes.
    allclose_nparray(expect_grad_abs.detach().numpy(),
                     output_grad_abs.asnumpy(),
                     atol=ATOL_POLAR_NON_CONTIGUOUS_GRAD_ABS,
                     equal_nan=True)
    allclose_nparray(expect_grad_angle.detach().numpy(),
                     output_grad_angle.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_polar_large_tensors(mode):
    """
    Feature: Large tensor polar test.
    Description: Test mint.polar handling of large tensors.
    Expectation: Expect correct results.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    abs_data = generate_random_abs((100, 50), dtype)
    angle_data = generate_random_angle((100, 50), dtype)

    abs_tensor = ms.tensor(abs_data)
    angle_tensor = ms.tensor(angle_data)
    pt_abs = torch.tensor(abs_data)
    pt_angle = torch.tensor(angle_data)

    expect_forward = generate_expect_forward_output(pt_abs, pt_angle)
    ms_forward = polar_forward(mode, abs_tensor, angle_tensor)

    allclose_nparray(expect_forward.detach().numpy(), ms_forward.asnumpy(),
                     equal_nan=True)

    if needs_backward(dtype):
        grad = torch.ones_like(expect_forward)
        expect_backward_abs, expect_backward_angle = \
            generate_expect_backward_output(pt_abs, pt_angle, grad)
        ms_grad_abs, ms_grad_angle = polar_backward(
            mode,
            abs_tensor, angle_tensor)
        allclose_nparray(expect_backward_abs.detach().numpy(),
                         ms_grad_abs.asnumpy(), equal_nan=True)
        allclose_nparray(expect_backward_angle.detach().numpy(),
                         ms_grad_angle.asnumpy(), equal_nan=True)
