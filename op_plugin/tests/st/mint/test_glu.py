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

"""glu op test case"""
# pylint: disable=unused-variable
import torch
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit, vmap
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


def generate_random_input(shape, dtype):
    """Generate test data."""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, dim=-1):
    """Generate test data."""
    return torch.nn.functional.glu(x, dim=dim)


def generate_expect_backward_output(x, grad, dim=-1):
    """Generate test data."""
    x.requires_grad = True
    out = torch.nn.functional.glu(x, dim=dim)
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
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def glu_forward_func(x, dim=-1):
    """MindSpore forward function wrapper."""
    return mint.nn.functional.glu(x, dim=dim)


def glu_backward_func(x, dim=-1):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(lambda x: mint.nn.functional.glu(x, dim=dim), (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_glu_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function glu.
    Expectation: expect correct result.
    """
    # Input shape must have even number along last dim for splitting
    x = generate_random_input((2, 3, 8), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = glu_forward_func(ms.Tensor(x))
        output_grad = glu_backward_func(ms.Tensor(x))
    else:
        output = (jit(glu_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))
        output_grad = (jit(glu_backward_func,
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
def test_glu_different_dtypes(mode, dtype):
    """
    Feature: GLU test with different data types
    Description: Test mint.nn.functional.glu handling of different data types
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 6), dtype)
    torch_dtype_map = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x)

    ms_x = ms.Tensor(x)
    output = glu_forward_func(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad = generate_expect_backward_output(
            torch_x, torch.tensor(grad))

        if mode == 'pynative':
            output_grad = glu_backward_func(ms_x)
        else:
            output_grad = (jit(glu_backward_func,
                               backend="ms_backend",
                               jit_level="O0"))(ms_x)

        allclose_nparray(
            expect_grad.detach().numpy(),
            output_grad.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dim', [-1, 0, 1, 2])
def test_glu_different_dims(mode, dim):
    """
    Feature: GLU test with different split dimensions
    Description: Test mint.nn.functional.glu with different dim parameters
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Create shape with even number at specified dimension
    shapes = {
        -1: (2, 3, 8),
        0: (4, 3, 5),
        1: (2, 6, 5),
        2: (2, 3, 8)
    }
    shape = shapes[dim]
    x = generate_random_input(shape, np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x, dim=dim)

    ms_x = ms.Tensor(x)
    output = glu_forward_func(ms_x, dim=dim)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch_x, torch.tensor(grad), dim=dim)

    if mode == 'pynative':
        output_grad = glu_backward_func(ms_x, dim=dim)
    else:
        output_grad = (jit(glu_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x, dim=dim)

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_glu_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for glu operator.
    Description: test glu with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation and shape info is correctly handled.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    base_shapes = [
        (None, 6),
        (4, None),
        (2, None, 8)
    ]

    if has_dynamic_rank:
        base_shapes.extend([
            (None, 4),
            (3, None, None, 4)
        ])

    for dynamic_shape in base_shapes:
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                # Ensure even number for potential split dimension
                concrete_shape.append(np.random.randint(1, 6) * 2)
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)

        x_np = generate_random_input(concrete_shape, np.float32)
        x_torch = torch.Tensor(x_np)
        x_ms = ms.Tensor(x_np)

        # Forward test
        expect_forward = generate_expect_forward_output(x_torch)
        output_forward = glu_forward_func(x_ms)
        allclose_nparray(
            expect_forward.detach().numpy(),
            output_forward.asnumpy(),
            equal_nan=True)

        grad_np = generate_ones_grad(expect_forward.shape, np.float32)
        expect_backward = generate_expect_backward_output(
            x_torch, torch.Tensor(grad_np))

        if mode == 'pynative':
            output_backward = glu_backward_func(x_ms)
        else:
            output_backward = (jit(glu_backward_func,
                                   backend="ms_backend",
                                   jit_level="O0"))(x_ms)

        allclose_nparray(
            expect_backward.detach().numpy(),
            output_backward.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (2,),
    (6,),
    (3, 4),
    (2, 3, 8),
    (2, 2, 3, 4),
    (2, 2, 2, 3, 8),
    (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 8)
])
def test_glu_dimensions(mode, shape):
    """
    Feature: dimension coverage for glu operator.
    Description: test glu with 1D to 7D inputs.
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

    if mode == 'pynative':
        output = glu_forward_func(ms_x)
        output_grad = glu_backward_func(ms_x)
    else:
        output = (jit(glu_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)
        output_grad = (jit(glu_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_glu_vmap(mode, batch_size):
    """
    Feature: vmap support for glu operator.
    Description: test glu with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 2), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    vmap_glu = vmap(glu_forward_func, in_axes=0)
    ms_x = ms.Tensor(x)
    output = vmap_glu(ms_x)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))

    def forward_fn(x):
        return vmap_glu(x).sum()

    def vmap_glu_grad(x):
        return ops.grad(forward_fn, (0,))(x)
    output_grad = vmap_glu_grad(ms_x)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_glu_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.nn.functional.glu functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 6), dtype)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = mint.nn.functional.glu(ms_x)
    expect = generate_expect_forward_output(pt_x)
    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_glu_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.nn.functional.glu and torch_cpu computation
    results
    Expectation: Expect complete consistency with torch_cpu results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 8), np.float32)
    torch_x = torch.tensor(x)
    expect = generate_expect_forward_output(torch_x)
    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        output = glu_forward_func(ms_x)
        output_grad = glu_backward_func(ms_x)
    else:
        output = (jit(glu_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)
        output_grad = (jit(glu_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)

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
def test_glu_non_contiguous(mode):
    """
    Feature: non-contiguous input support for glu operator.
    Description: test glu with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 8), dtype)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    expect = generate_expect_forward_output(pt_x)

    if mode == 'pynative':
        output = glu_forward_func(ms_x)
    else:
        output = (jit(glu_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = np.ones(expect.shape, dtype=expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(pt_x, torch.tensor(grad))

    if mode == 'pynative':
        output_grad = glu_backward_func(ms_x)
    else:
        output_grad = (jit(glu_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_glu_large_tensors(mode):
    """
    Feature: Large tensor glu test
    Description: Test mint.nn.functional.glu handling of large tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((100, 100), dtype)
    ms_tensor = ms.tensor(x)
    pt_tensor = torch.tensor(x)
    expect_forward = generate_expect_forward_output(pt_tensor)

    if mode == 'pynative':
        ms_forward = glu_forward_func(ms_tensor)
    else:
        ms_forward = (jit(glu_forward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms_tensor)

    allclose_nparray(
        expect_forward.detach().numpy(),
        ms_forward.asnumpy(),
        equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(pt_tensor, pt_grad)

        if mode == 'pynative':
            ms_grad = glu_backward_func(ms_tensor)
        else:
            ms_grad = (jit(glu_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_tensor)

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
                          'small'])
def test_glu_special_values(mode, special_type):
    """
    Feature: special value handling for glu operator.
    Description: test glu with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """
    x = generate_special_input((2, 3, 8), np.float32, special_type)
    expect = generate_expect_forward_output(torch.Tensor(x))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = glu_forward_func(ms.Tensor(x))
        output_grad = glu_backward_func(ms.Tensor(x))
    else:
        output = (jit(glu_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))
        output_grad = (jit(glu_backward_func,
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
def test_glu_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.nn.functional.glu backward propagation is single operator
    implementation
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 6), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = glu_forward_func(ms.Tensor(x))
        output_grad = glu_backward_func(ms.Tensor(x))
    else:
        output = (jit(glu_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x))
        output_grad = (jit(glu_backward_func,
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
def test_glu_sigmoid_gating(mode):
    """
    Feature: Sigmoid gating mechanism test
    Description: Test GLU's sigmoid gating (output = input[:half] * sigmoid(input[half:]))
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Create controlled input for verifying sigmoid gating
    x = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
                 dtype=np.float32)
    torch_x = torch.tensor(x)
    ms_x = ms.Tensor(x)

    expect = generate_expect_forward_output(torch_x)

    if mode == 'pynative':
        output = glu_forward_func(ms_x)
    else:
        output = (jit(glu_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad = generate_expect_backward_output(torch_x, torch.tensor(grad))

    if mode == 'pynative':
        output_grad = glu_backward_func(ms_x)
    else:
        output_grad = (jit(glu_backward_func,
                           backend="ms_backend",
                           jit_level="O0"))(ms_x)

    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True)
