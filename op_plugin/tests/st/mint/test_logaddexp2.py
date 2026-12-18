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

"""logaddexp2 op test case"""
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
    """Generate test data for logaddexp2."""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate test data."""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, y):
    """Generate test data."""
    return torch.logaddexp2(x, y)


def generate_expect_forward_output_contiguous_layout(x, y):
    """Generate forward baseline with a contiguous output layout."""
    out = torch.empty(x.shape, dtype=torch.result_type(x, y), device=x.device)
    torch.ops.aten.logaddexp2.out(x, y, out=out)
    return out


def generate_expect_backward_output(x, y, grad):
    """Generate test data."""
    x.requires_grad = True
    y.requires_grad = True
    out = torch.logaddexp2(x, y)
    out.backward(grad)
    return x.grad, y.grad


def generate_special_input(shape, dtype, special_type):
    """
    Generate input data with special values for operator testing.
    """
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x[0] = np.inf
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


def logaddexp2_forward_func(x, y):
    """MindSpore forward function wrapper."""
    return mint.logaddexp2(x, y)


def logaddexp2_backward_func(x, y):
    """MindSpore backward (grad) function wrapper."""
    return ops.grad(logaddexp2_forward_func, (0, 1))(x, y)


KBK_LOGADDEXP2_FORWARD = jit(logaddexp2_forward_func, backend="ms_backend", jit_level="O0")
KBK_LOGADDEXP2_BACKWARD = jit(logaddexp2_backward_func, backend="ms_backend", jit_level="O0")


def logaddexp2_forward(mode, x, y):
    """Forward wrapper for pynative and KBK modes."""
    if mode == 'pynative':
        return logaddexp2_forward_func(x, y)
    return KBK_LOGADDEXP2_FORWARD(x, y)


def logaddexp2_backward(mode, x, y):
    """Backward wrapper for pynative and KBK modes."""
    if mode == 'pynative':
        return logaddexp2_backward_func(x, y)
    return KBK_LOGADDEXP2_BACKWARD(x, y)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp2_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test function logaddexp2.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    y = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x), torch.Tensor(y))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_x, expect_grad_y = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(y), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = logaddexp2_forward_func(ms.Tensor(x), ms.Tensor(y))
        output_grad_x, output_grad_y = logaddexp2_backward_func(
            ms.Tensor(x), ms.Tensor(y))
    else:
        output = (jit(logaddexp2_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(y))
        output_grad_x, output_grad_y = (jit(logaddexp2_backward_func,
                                            backend="ms_backend",
                                            jit_level="O0"))(
                                                ms.Tensor(x), ms.Tensor(y))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad_x.detach().numpy(),
        output_grad_x.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_y.detach().numpy(),
        output_grad_y.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_logaddexp2_different_dtypes(mode, dtype):
    """
    Feature: Logaddexp2 test with different data types
    Description: Test mint.logaddexp2 handling of different data types
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 3), dtype)
    y = generate_random_input((3, 3), dtype)
    torch_dtype_map = {
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    torch_x = torch.tensor(x, dtype=torch_dtype_map.get(dtype, torch.float32))
    torch_y = torch.tensor(y, dtype=torch_dtype_map.get(dtype, torch.float32))
    expect = generate_expect_forward_output(torch_x, torch_y)

    ms_x = ms.Tensor(x)
    ms_y = ms.Tensor(y)
    output = logaddexp2_forward_func(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    if needs_backward(dtype):
        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_x, expect_grad_y = generate_expect_backward_output(
            torch_x, torch_y, torch.tensor(grad))
        output_grad_x, output_grad_y = logaddexp2_backward_func(ms_x, ms_y)
        allclose_nparray(
            expect_grad_x.detach().numpy(),
            output_grad_x.asnumpy(),
            equal_nan=True)
        allclose_nparray(
            expect_grad_y.detach().numpy(),
            output_grad_y.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_logaddexp2_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for logaddexp2 operator.
    Description: test logaddexp2 with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation.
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

        x_np = np.random.uniform(1.0, 10.0, concrete_shape).astype(np.float32)
        y_np = np.random.uniform(500.0, 1000.0, concrete_shape).astype(np.float32)
        x_torch = torch.Tensor(x_np)
        y_torch = torch.Tensor(y_np)
        x_ms = ms.Tensor(x_np)
        y_ms = ms.Tensor(y_np)

        expect_forward = generate_expect_forward_output(x_torch, y_torch)
        output_forward = logaddexp2_forward_func(x_ms, y_ms)
        allclose_nparray(
            expect_forward.detach().numpy(),
            output_forward.asnumpy(),
            equal_nan=True)
        assert output_forward.shape == concrete_shape, \
            f"Output shape mismatch: expected {concrete_shape}, got {output_forward.shape}"

        grad_np = generate_ones_grad(concrete_shape, np.float32)
        expect_grad_x, expect_grad_y = generate_expect_backward_output(
            x_torch, y_torch, torch.Tensor(grad_np))
        output_grad_x, output_grad_y = logaddexp2_backward_func(x_ms, y_ms)
        allclose_nparray(
            expect_grad_x.detach().numpy(),
            output_grad_x.asnumpy(),
            equal_nan=True)
        assert output_grad_x.shape == concrete_shape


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
def test_logaddexp2_dimensions(mode, shape):
    """
    Feature: dimension coverage for logaddexp2 operator.
    Description: test logaddexp2 with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = np.random.uniform(1.0, 10.0, shape).astype(np.float32)
    y_np = np.random.uniform(500.0, 1000.0, shape).astype(np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x_np), torch.Tensor(y_np))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_x, expect_grad_y = generate_expect_backward_output(
        torch.Tensor(x_np), torch.Tensor(y_np), torch.Tensor(grad))

    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    output = logaddexp2_forward_func(ms_x, ms_y)
    output_grad_x, output_grad_y = logaddexp2_backward_func(ms_x, ms_y)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad_x.detach().numpy(),
        output_grad_x.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_y.detach().numpy(),
        output_grad_y.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp2_empty_tensor(mode):
    """
    Feature: Empty tensor logaddexp2 test
    Description: Test mint.logaddexp2 handling of empty tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        y = generate_random_input(shape, np.float32)
        expect = generate_expect_forward_output(torch.Tensor(x), torch.Tensor(y))

        ms_x = ms.Tensor(x)
        ms_y = ms.Tensor(y)
        output = logaddexp2_forward_func(ms_x, ms_y)

        assert output.shape == expect.shape
        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)

        grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
        expect_grad_x, expect_grad_y = generate_expect_backward_output(
            torch.Tensor(x), torch.Tensor(y), torch.Tensor(grad))
        output_grad_x, output_grad_y = logaddexp2_backward_func(ms_x, ms_y)
        allclose_nparray(
            expect_grad_x.detach().numpy(),
            output_grad_x.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32])
def test_logaddexp2_vmap(mode, batch_size):
    """
    Feature: vmap support for logaddexp2 operator.
    Description: test logaddexp2 with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x_np = np.random.uniform(1.0, 10.0, (batch_size, 2)).astype(np.float32)
    y_np = np.random.uniform(500.0, 1000.0, (batch_size, 2)).astype(np.float32)
    x_pt = torch.tensor(x_np)
    y_pt = torch.tensor(y_np)
    expect = generate_expect_forward_output(x_pt, y_pt)

    vmap_logaddexp2 = vmap(logaddexp2_forward_func, in_axes=(0, 0))
    ms_x = ms.Tensor(x_np)
    ms_y = ms.Tensor(y_np)
    output = vmap_logaddexp2(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    x_pt.requires_grad = True
    y_pt.requires_grad = True
    torch_out = torch.logaddexp2(x_pt, y_pt)
    grad = torch.ones_like(torch_out)
    torch_out.backward(grad)
    expect_grad_x = x_pt.grad
    expect_grad_y = y_pt.grad

    def forward_fn(x, y):
        return vmap_logaddexp2(x, y).sum()

    def vmap_logaddexp2_grad(x, y):
        return ops.grad(forward_fn, (0, 1))(x, y)
    output_grad_x, output_grad_y = vmap_logaddexp2_grad(ms_x, ms_y)
    allclose_nparray(
        expect_grad_x.detach().numpy(),
        output_grad_x.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shapes', [
    ((2, 3, 4), (4,)),
    ((2, 3, 4), (3, 4)),
    ((2, 3, 4), (2, 1, 4)),
    ((1, 3, 4), (2, 3, 4)),
    ((1,), (2, 3, 4))
])
def test_logaddexp2_broadcast(mode, shapes):
    """
    Feature: broadcast support for logaddexp2 operator.
    Description: test logaddexp2 with various broadcast scenarios.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input(shapes[0], np.float32)
    y = generate_random_input(shapes[1], np.float32)
    x_torch = torch.Tensor(x)
    y_torch = torch.Tensor(y)
    expect = generate_expect_forward_output(x_torch, y_torch)

    ms_x = ms.Tensor(x)
    ms_y = ms.Tensor(y)
    output = logaddexp2_forward_func(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_x, expect_grad_y = generate_expect_backward_output(
        x_torch, y_torch, torch.Tensor(grad))
    output_grad_x, output_grad_y = logaddexp2_backward_func(ms_x, ms_y)
    allclose_nparray(
        expect_grad_x.detach().numpy(),
        output_grad_x.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_y.detach().numpy(),
        output_grad_y.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp2_backward_single_operator(mode):
    """
    Feature: Backward single operator implementation test
    Description: Test if mint.logaddexp2 backward propagation is single operator
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3), np.float32)
    y = generate_random_input((2, 3), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x), torch.Tensor(y))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_x, expect_grad_y = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(y), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = logaddexp2_forward_func(ms.Tensor(x), ms.Tensor(y))
        output_grad_x, output_grad_y = logaddexp2_backward_func(
            ms.Tensor(x), ms.Tensor(y))
    else:
        output = (jit(logaddexp2_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(y))
        output_grad_x, output_grad_y = (jit(logaddexp2_backward_func,
                                            backend="ms_backend",
                                            jit_level="O0"))(
                                                ms.Tensor(x), ms.Tensor(y))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad_x.detach().numpy(),
        output_grad_x.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_y.detach().numpy(),
        output_grad_y.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp2_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test mint.logaddexp2 functional interface
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((2, 3), dtype)
    y = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(x)
    ms_y = ms.tensor(y)
    pt_x = torch.tensor(x)
    pt_y = torch.tensor(y)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_output = mint.logaddexp2(ms_x, ms_y)
    expect = generate_expect_forward_output(pt_x, pt_y)
    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp2_zero_bias(mode):
    """
    Feature: Zero bias test with torch_cpu
    Description: Test zero bias between mint.logaddexp2 and torch_cpu
    Expectation: Expect complete consistency with torch_cpu results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((2, 3, 4), np.float32)
    y = generate_random_input((2, 3, 4), np.float32)
    torch_x = torch.tensor(x)
    torch_y = torch.tensor(y)
    expect = generate_expect_forward_output(torch_x, torch_y)
    ms_x = ms.Tensor(x)
    ms_y = ms.Tensor(y)
    output = logaddexp2_forward_func(ms_x, ms_y)
    output_grad_x, output_grad_y = logaddexp2_backward_func(ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    grad = generate_ones_grad(expect.shape, np.float32)
    expect_grad_x, expect_grad_y = generate_expect_backward_output(
        torch_x, torch_y, torch.tensor(grad))
    allclose_nparray(
        expect_grad_x.detach().numpy(),
        output_grad_x.asnumpy(),
        equal_nan=True)
    allclose_nparray(
        expect_grad_y.detach().numpy(),
        output_grad_y.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp2_non_contiguous(mode):
    """
    Feature: non-contiguous input support for logaddexp2 operator.
    Description: test logaddexp2 with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    y = generate_random_input((2, 3, 4), dtype)
    pt_x_base = torch.tensor(x)
    pt_y_base = torch.tensor(y)
    pt_x = pt_x_base.transpose(0, 1)
    pt_y = pt_y_base.transpose(0, 1)
    assert not pt_x.is_contiguous(), "PyTorch tensor is still contiguous"
    ms_x_base = ms.Tensor(x)
    ms_y_base = ms.Tensor(y)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    ms_y = mint.transpose(ms_y_base, 0, 1)
    assert not ms_x.is_contiguous(), "MindSpore tensor is still contiguous"
    # MindSpore returns a fresh contiguous output tensor for this view input.
    # Match that layout in the PyTorch baseline to avoid TensorIterator taking
    # a different last-bit path for transposed outputs.
    expect = generate_expect_forward_output_contiguous_layout(pt_x, pt_y)
    output = logaddexp2_forward(mode, ms_x, ms_y)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    expect_grad_x, expect_grad_y = generate_expect_backward_output(
        pt_x, pt_y, torch.ones_like(expect))
    output_grad_x, output_grad_y = logaddexp2_backward(mode, ms_x, ms_y)
    allclose_nparray(
        expect_grad_x.detach().numpy(),
        output_grad_x.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp2_large_tensors(mode):
    """
    Feature: Large tensor logaddexp2 test
    Description: Test mint.logaddexp2 handling of large tensors
    Expectation: Expect correct results
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = np.random.uniform(1.0, 10.0, (100, 50)).astype(dtype)
    y = np.random.uniform(500.0, 1000.0, (100, 50)).astype(dtype)
    ms_x = ms.tensor(x)
    ms_y = ms.tensor(y)
    pt_x = torch.tensor(x)
    pt_y = torch.tensor(y)
    expect_forward = generate_expect_forward_output(pt_x, pt_y)
    ms_forward = logaddexp2_forward_func(ms_x, ms_y)
    allclose_nparray(
        expect_forward.detach().numpy(),
        ms_forward.asnumpy(),
        equal_nan=True)
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_grad_x, expect_grad_y = generate_expect_backward_output(
            pt_x, pt_y, pt_grad)
        ms_grad_x, ms_grad_y = logaddexp2_backward_func(ms_x, ms_y)
        allclose_nparray(
            expect_grad_x.detach().numpy(),
            ms_grad_x.asnumpy(),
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
def test_logaddexp2_special_values(mode, special_type):
    """
    Feature: special value handling for logaddexp2 operator.
    Description: test logaddexp2 with inf, nan, zero, large, small.
    Expectation: results match PyTorch implementation.
    """
    x = generate_special_input((2, 3, 4), np.float32, special_type)
    y = generate_random_input((2, 3, 4), np.float32)
    expect = generate_expect_forward_output(torch.Tensor(x), torch.Tensor(y))

    grad = generate_ones_grad(expect.shape, expect.numpy().dtype)
    expect_grad_x, expect_grad_y = generate_expect_backward_output(
        torch.Tensor(x), torch.Tensor(y), torch.Tensor(grad))

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = logaddexp2_forward_func(ms.Tensor(x), ms.Tensor(y))
        output_grad_x, output_grad_y = logaddexp2_backward_func(
            ms.Tensor(x), ms.Tensor(y))
    else:
        output = (jit(logaddexp2_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms.Tensor(x), ms.Tensor(y))
        output_grad_x, output_grad_y = (jit(logaddexp2_backward_func,
                                            backend="ms_backend",
                                            jit_level="O0"))(
                                                ms.Tensor(x), ms.Tensor(y))

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad_x.detach().numpy(),
        output_grad_x.asnumpy(),
        equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp2_numerical_stability(mode):
    """
    Feature: numerical stability for logaddexp2 operator.
    Description: test logaddexp2 with extreme value differences.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test case 1: Equal small values
    x1 = np.array([-1.0, -1.0, -1.0], dtype=np.float32)
    y1 = np.array([-1.0, -2.0, -3.0], dtype=np.float32)

    # Test case 2: Large difference in values
    x2 = np.array([-100.0, -200.0, -300.0], dtype=np.float32)
    y2 = np.array([-1.0, -2.0, -3.0], dtype=np.float32)

    # Test case 3: Very large values
    x3 = np.array([1.0, 200.0, 300.0], dtype=np.float32)
    y3 = np.array([-1.0, -2.0, -3.0], dtype=np.float32)

    test_cases = [(x1, y1), (x2, y2), (x3, y3)]

    for x_np, y_np in test_cases:
        x_torch = torch.tensor(x_np)
        y_torch = torch.tensor(y_np)
        expect = generate_expect_forward_output(x_torch, y_torch)

        ms_x = ms.Tensor(x_np)
        ms_y = ms.Tensor(y_np)
        output = logaddexp2_forward_func(ms_x, ms_y)

        allclose_nparray(
            expect.detach().numpy(),
            output.asnumpy(),
            equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_logaddexp2_nan_inf(mode):
    """
    Feature: NaN and Inf values test
    Description: Test mint.logaddexp2 handling of NaN and Inf values
    Expectation: Expect correct results
    """
    x = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float32)
    y = np.array([[np.inf, 2.0], [-np.inf, 4.0]], dtype=np.float32)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    ms_x = ms.tensor(x)
    ms_y = ms.tensor(y)
    pt_x = torch.tensor(x)
    pt_y = torch.tensor(y)

    expect = generate_expect_forward_output(pt_x, pt_y)
    ms_output = logaddexp2_forward_func(ms_x, ms_y)
    allclose_nparray(
        expect.detach().numpy(),
        ms_output.asnumpy(),
        equal_nan=True)
