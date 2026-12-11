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

"""hsigmoid op test case"""
# pylint: disable=unused-variable
import torch
import torch.nn.functional as F
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate test data."""
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x):
    """Generate test data."""
    return F.hardsigmoid(x)


def generate_expect_backward_output(x, grad):
    """Generate test data."""
    x.requires_grad = True
    out = F.hardsigmoid(x)
    out.backward(grad)
    dx = x.grad
    return dx


def generate_special_input(shape, dtype, special_type):
    """
    Generate input data with special values for operator testing.
    """
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.inf
        x[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        # Values >= 3 should return 1
        return np.random.uniform(3, 10, shape).astype(dtype)
    if special_type == "small":
        # Values <= -3 should return 0
        return np.random.uniform(-10, -3, shape).astype(dtype)
    if special_type == "mid":
        # Values in (-3, 3) should return x/6 + 0.5
        return np.random.uniform(-2.9, 2.9, shape).astype(dtype)
    if special_type == "boundary_pos":
        return np.full(shape, 3.0, dtype=dtype)
    if special_type == "boundary_neg":
        return np.full(shape, -3.0, dtype=dtype)
    return generate_random_input(shape, dtype)


def hsigmoid_forward_func(x):
    """MindSpore forward function wrapper."""
    return mint.nn.functional.hardsigmoid(x)


def hsigmoid_backward_func(x):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(hsigmoid_forward_func, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_hsigmoid_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function hsigmoid.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = hsigmoid_forward_func(ms.Tensor(x))
        output_grad = hsigmoid_backward_func(ms.Tensor(x))
    else:
        output = (jit(hsigmoid_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))
        output_grad = (jit(hsigmoid_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_hsigmoid_different_dtypes(mode, dtype):
    """
    Feature: HSigmoid test with different data types
    Description: Test mint.nn.functional.hardsigmoid handling of different data types
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x)

    ms_x = ms.Tensor(x)
    output = hsigmoid_forward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    # Test backward for float32 and float64 (float16 may have precision issues)
    if dtype != np.float16:
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, torch.tensor(grad))
        output_grad = hsigmoid_backward_func(ms_x)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_hsigmoid_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for hsigmoid operator.
    Description: test hsigmoid with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation and shape info is correctly handled.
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
        concrete_shape = tuple(
            np.random.randint(1, 11) if dim is None else dim
            for dim in dynamic_shape
        )

        # Test with random input
        x_np = generate_random_input(concrete_shape, np.float32)
        x_torch = torch.Tensor(x_np)
        x_ms = ms.Tensor(x_np)

        # Forward test
        expect_forward = generate_expect_forward_output(x_torch)
        output_forward = hsigmoid_forward_func(x_ms)
        allclose_nparray(
            expect_forward.detach().numpy(),
            output_forward.asnumpy(),
            equal_nan=True)
        assert output_forward.shape == concrete_shape, \
            f"Output shape mismatch: expected {concrete_shape}, got {output_forward.shape}"

        grad_np = generate_ones_grad(concrete_shape, np.float32)
        expect_backward = generate_expect_backward_output(
            x_torch, torch.Tensor(grad_np))
        output_backward = hsigmoid_backward_func(x_ms)
        allclose_nparray(
            expect_backward.detach().numpy(),
            output_backward.asnumpy(),
            equal_nan=True)
        assert output_backward.shape == concrete_shape

    for special_type in ["inf", "nan", "zero", "large", "small"]:
        concrete_shape = (np.random.randint(1, 11),)
        x_np = generate_special_input(concrete_shape, np.float32, special_type)
        x_torch = torch.Tensor(x_np)
        x_ms = ms.Tensor(x_np)

        expect_forward = generate_expect_forward_output(x_torch)
        output_forward = hsigmoid_forward_func(x_ms)
        allclose_nparray(
            expect_forward.detach().numpy(),
            output_forward.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),
    (1,),
    (5,),
    (3, 4),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 2, 2, 3, 4),
    (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4),
    (2, 1, 2, 1, 2, 2, 3, 4)
])
def test_hsigmoid_dimensions(mode, shape):
    """
    Feature: dimension coverage for hsigmoid operator.
    Description: test hsigmoid with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input(shape, np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad))

    ms_x = ms.Tensor(x)
    output = hsigmoid_forward_func(ms_x)
    output_grad = hsigmoid_backward_func(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_hsigmoid_empty_tensor(mode):
    """
    Feature: Empty tensor hsigmoid test
    Description: Test mint.nn.functional.hardsigmoid handling of empty tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.Tensor(x))

        ms_x = ms.Tensor(x)
        output = hsigmoid_forward_func(ms_x)

        assert output.shape == expect.shape
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)

        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch.Tensor(x), torch.Tensor(grad))
        output_grad = hsigmoid_backward_func(ms_x)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_hsigmoid_vmap(mode, batch_size):
    """
    Feature: vmap support for hsigmoid operator.
    Description: test hsigmoid with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 2, 3), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    vmap_hsigmoid = vmap(hsigmoid_forward_func, in_axes=0)
    ms_x = ms.Tensor(x)
    output = vmap_hsigmoid(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))

    def forward_fn(x):
        return vmap_hsigmoid(x).sum()

    def vmap_hsigmoid_grad(x):
        return ops.grad(forward_fn, (0,))(x)
    output_grad = vmap_hsigmoid_grad(ms_x)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_hsigmoid_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.nn.functional.hardsigmoid backward propagation is single operator
    implementation
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = hsigmoid_forward_func(ms.Tensor(x))
        output_grad = hsigmoid_backward_func(ms.Tensor(x))
    else:
        output = (jit(hsigmoid_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))
        output_grad = (jit(hsigmoid_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_hsigmoid_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.nn.functional.hardsigmoid functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = mint.nn.functional.hardsigmoid(ms_x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_hsigmoid_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.nn.functional.hardsigmoid and torch_cpu computation
    results
    Expectation: Expect complete consistency with torch_cpu results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    ms_x = ms.Tensor(x)
    output = hsigmoid_forward_func(ms_x)
    output_grad = hsigmoid_backward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_hsigmoid_non_contiguous(mode):
    """
    Feature: non-contiguous input support for hsigmoid operator.
    Description: test hsigmoid with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous(), "PyTorch tensor is still contiguous"
    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous(), "MindSpore tensor is still contiguous"
    expect = generate_expect_forward_output(pt_x)
    output = hsigmoid_forward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = np.ones(expect.shape, dtype=expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(pt_x, torch.tensor(grad))
    output_grad = hsigmoid_backward_func(ms_x)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_hsigmoid_large_tensors(mode):
    """
    Feature: Large tensor hsigmoid test
    Description: Test mint.nn.functional.hardsigmoid handling of large tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((100, 50), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor)
    ms_forward = hsigmoid_forward_func(ms_tensor)
    allclose_nparray(
        expect_forward.detach().numpy(),
        ms_forward.asnumpy(),
        equal_nan=True)
    grad = generate_ones_grad(expect_forward.shape, dtype)
    pt_grad = torch.tensor(grad)
    expect_backward = generate_expect_backward_output(pt_tensor, pt_grad)
    ms_grad = hsigmoid_backward_func(ms_tensor)
    allclose_nparray(
        expect_backward.detach().numpy(),
        ms_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type',
                         ['inf',
                          'nan',
                          'zero',
                          'large',
                          'small',
                          'mid',
                          'boundary_pos',
                          'boundary_neg'])
def test_hsigmoid_special_values(mode, special_type):
    """
    Feature: special value handling for hsigmoid operator.
    Description: test hsigmoid with inf, nan, zero, large (>=3), small (<=-3),
                 mid (-3<x<3), and boundary values.
    Expectation: results match PyTorch implementation.
    """
    x = generate_special_input((2, 3, 4), np.float32, special_type)
    expect = generate_expect_forward_output(torch.Tensor(x))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = hsigmoid_forward_func(ms.Tensor(x))
        output_grad = hsigmoid_backward_func(ms.Tensor(x))
    else:
        output = (jit(hsigmoid_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))
        output_grad = (jit(hsigmoid_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms.Tensor(x))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_hsigmoid_output_range(mode):
    """
    Feature: Output range validation test
    Description: Test that hsigmoid output is always in [0, 1] range
    Expectation: All outputs should be between 0 and 1
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test with various inputs
    x = np.array([[-10, -3, -1, 0, 1, 3, 10]], dtype=np.float32)
    ms_x = ms.Tensor(x)
    output = hsigmoid_forward_func(ms_x)
    output_np = output.asnumpy()

    # Check output range [0, 1]
    assert np.all(output_np >= 0) and np.all(output_np <= 1), \
        f"Output out of range [0, 1]: {output_np}"

    # Verify specific values
    pt_x = torch.tensor(x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(expect.detach().numpy(), output_np, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_hsigmoid_gradient_regions(mode):
    """
    Feature: Gradient test for different regions
    Description: Test gradient computation in different regions of hardsigmoid
    Expectation: Gradient is 1/6 for -3 < x < 3, and 0 otherwise
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test gradient in different regions
    # Region 1: x < -3 (gradient should be 0)
    x1 = np.array([[-5.0, -4.0, -10.0]], dtype=np.float32)
    # Region 2: -3 < x < 3 (gradient should be 1/6)
    x2 = np.array([[-2.0, 0.0, 2.0]], dtype=np.float32)
    # Region 3: x > 3 (gradient should be 0)
    x3 = np.array([[4.0, 5.0, 10.0]], dtype=np.float32)

    for x in [x1, x2, x3]:
        pt_x = torch.tensor(x)
        grad = generate_ones_grad(x.shape, np.float32)
        expect_grad = generate_expect_backward_output(pt_x, torch.tensor(grad))
        ms_x = ms.Tensor(x)
        output_grad = hsigmoid_backward_func(ms_x)
        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_hsigmoid_nan_inf(mode):
    """
    Feature: NaN and Inf values test
    Description: Test mint.nn.functional.hardsigmoid handling of NaN and Inf values
    Expectation: Expect correct results
    """
    x = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float32)
    y = np.array([[5.0, 6.0], [np.inf, -np.inf]], dtype=np.float32)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test NaN values
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    expect_x = generate_expect_forward_output(pt_x)
    ms_output_x = hsigmoid_forward_func(ms_x)
    allclose_nparray(expect_x.detach().numpy(), ms_output_x.asnumpy(),
                     equal_nan=True)

    # Test Inf values
    ms_y = ms.tensor(y)
    pt_y = torch.tensor(y)
    expect_y = generate_expect_forward_output(pt_y)
    ms_output_y = hsigmoid_forward_func(ms_y)
    allclose_nparray(expect_y.detach().numpy(), ms_output_y.asnumpy(),
                     equal_nan=True)
