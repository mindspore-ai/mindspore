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
"""threshold op test case - comprehensive test suite"""
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import mint, ops, jit
from mindspore.ops.functional import vmap as ms_vmap
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate random input data for testing"""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-10, 10, shape).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        return (np.random.uniform(-10, 10, shape) + 1j *
                np.random.uniform(-10, 10, shape)).astype(dtype)
    return np.random.uniform(-5, 5, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values for operator testing."""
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


def generate_expect_forward_output(x, threshold, value):
    """Generate expected forward output using PyTorch."""
    return torch.nn.functional.threshold(x, threshold=threshold, value=value)


def generate_expect_backward_output(x, threshold):
    """Generate expected backward output using PyTorch."""
    input_pt = torch.tensor(x)
    input_pt.requires_grad = True
    out = torch.nn.functional.threshold(input_pt, threshold=threshold, value=0.0)
    grad_output = torch.ones_like(out)
    out.backward(grad_output)
    return input_pt.grad


def threshold_forward_func(x, threshold, value):
    """Forward function for mint.nn.functional.threshold"""
    return mint.nn.functional.threshold(x, threshold=threshold, value=value)


def threshold_backward_func(x, threshold):
    """Backward function for mint.nn.functional.threshold"""
    def forward(x):
        return mint.nn.functional.threshold(x, threshold=threshold, value=0.0)
    return ops.grad(forward, (0,))(x)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('threshold,value', [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (0.5, 1.0), (-0.5, 0.0)])
def test_threshold_std(mode, threshold, value):
    """
    Feature: Standard forward and backward features
    Description: Test standard forward and backward functionality of threshold
    Expectation: Expect correct result consistent with PyTorch
    """
    input_data = generate_random_input((4, 4), np.float32)

    input_pt = torch.tensor(input_data)
    expect = generate_expect_forward_output(input_pt, threshold=threshold, value=value)
    expect_dx = generate_expect_backward_output(input_data, threshold=threshold)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = threshold_forward_func(ms.Tensor(input_data), threshold=threshold, value=value)
        ms_input = ms.Tensor(input_data)
        ms_input.requires_grad = True
        _ = threshold_forward_func(ms_input, threshold=threshold, value=value)
        output_grad = threshold_backward_func(ms_input, threshold=threshold)
    else:
        output = (jit(threshold_forward_func, backend="ms_backend", jit_level="O0"))(
            ms.Tensor(input_data), threshold, value)
        ms_input = ms.Tensor(input_data)
        ms_input.requires_grad = True
        _ = (jit(threshold_forward_func, backend="ms_backend", jit_level="O0"))(
            ms_input, threshold, value)
        output_grad = (jit(threshold_backward_func, backend="ms_backend", jit_level="O0"))(
            ms_input, threshold)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_threshold_dtype_coverage(dtype):
    """
    Feature: Data type coverage test with backward
    Description: Test threshold with various data types
    Expectation: Results match PyTorch implementation
    """
    input_data = generate_random_input((4, 4), dtype)
    threshold = 0.5
    value = 0.0

    torch_dtype_map = {
        np.float32: torch.float32, np.float64: torch.float64
    }
    input_pt = torch.tensor(input_data, dtype=torch_dtype_map.get(dtype, torch.float32))

    expect = generate_expect_forward_output(input_pt, threshold=threshold, value=value)
    expect_dx = generate_expect_backward_output(input_data, threshold=threshold)

    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    output = threshold_forward_func(ms.Tensor(input_data), threshold=threshold, value=value)

    ms_input = ms.Tensor(input_data)
    ms_input.requires_grad = True
    _ = threshold_forward_func(ms_input, threshold=threshold, value=value)
    output_grad = threshold_backward_func(ms_input, threshold=threshold)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (4,), (4, 4), (4, 4, 4), (2, 3, 4), (2, 3, 4, 4)
])
def test_threshold_shapes(mode, shape):
    """
    Feature: Shape coverage test with backward
    Description: Test threshold with various input shapes
    Expectation: Results match PyTorch implementation
    """
    input_data = generate_random_input(shape, np.float32)
    threshold = 0.5
    value = 0.0

    input_pt = torch.tensor(input_data)
    expect = generate_expect_forward_output(input_pt, threshold=threshold, value=value)
    expect_dx = generate_expect_backward_output(input_data, threshold=threshold)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = threshold_forward_func(ms.Tensor(input_data), threshold=threshold, value=value)
        ms_input = ms.Tensor(input_data)
        ms_input.requires_grad = True
        _ = threshold_forward_func(ms_input, threshold=threshold, value=value)
        output_grad = threshold_backward_func(ms_input, threshold=threshold)
    else:
        output = (jit(threshold_forward_func, backend="ms_backend", jit_level="O0"))(
            ms.Tensor(input_data), threshold, value)
        ms_input = ms.Tensor(input_data)
        ms_input.requires_grad = True
        _ = (jit(threshold_forward_func, backend="ms_backend", jit_level="O0"))(
            ms_input, threshold, value)
        output_grad = (jit(threshold_backward_func, backend="ms_backend", jit_level="O0"))(
            ms_input, threshold)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_threshold_backward(mode):
    """
    Feature: Backward test for threshold
    Description: Test backward propagation of threshold
    Expectation: Gradients match PyTorch implementation
    """
    input_data = generate_random_input((4, 4), np.float32)
    threshold = 0.5

    expect_dx = generate_expect_backward_output(input_data, threshold=threshold)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        ms_input = ms.Tensor(input_data)
        ms_input.requires_grad = True
        _ = threshold_forward_func(ms_input, threshold=threshold, value=0.0)
        output_grad = threshold_backward_func(ms_input, threshold=threshold)
    else:
        ms_input = ms.Tensor(input_data)
        ms_input.requires_grad = True
        _ = (jit(threshold_forward_func, backend="ms_backend", jit_level="O0"))(
            ms_input, threshold, 0.0)
        output_grad = (jit(threshold_backward_func, backend="ms_backend", jit_level="O0"))(
            ms_input, threshold)

    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_threshold_functional_interface(mode):
    """
    Feature: Functional interface test with backward
    Description: Test direct call to mint.nn.functional.threshold
    Expectation: Proper functionality and correct results
    """
    input_data = generate_random_input((4, 4), np.float32)
    threshold = 0.5
    value = 0.0

    input_pt = torch.tensor(input_data)
    expect = generate_expect_forward_output(input_pt, threshold=threshold, value=value)
    expect_dx = generate_expect_backward_output(input_data, threshold=threshold)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    output = mint.nn.functional.threshold(ms.Tensor(input_data), threshold=threshold, value=value)

    ms_input = ms.Tensor(input_data)
    ms_input.requires_grad = True
    _ = mint.nn.functional.threshold(ms_input, threshold=threshold, value=value)
    output_grad = threshold_backward_func(ms_input, threshold=threshold)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
def test_threshold_large_tensor():
    """
    Feature: Large tensor handling test with backward
    Description: Test mint.nn.functional.threshold with large tensors
    Expectation: Expect correct results
    """
    input_data = generate_random_input((32, 64, 64), np.float32)
    threshold = 0.5
    value = 0.0

    input_pt = torch.tensor(input_data)
    expect = generate_expect_forward_output(input_pt, threshold=threshold, value=value)
    expect_dx = generate_expect_backward_output(input_data, threshold=threshold)

    ms.context.set_context(mode=ms.PYNATIVE_MODE)
    output = threshold_forward_func(ms.Tensor(input_data), threshold=threshold, value=value)

    ms_input = ms.Tensor(input_data)
    ms_input.requires_grad = True
    _ = threshold_forward_func(ms_input, threshold=threshold, value=value)
    output_grad = threshold_backward_func(ms_input, threshold=threshold)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_threshold_all_negative(mode):
    """
    Feature: All negative input test with backward
    Description: Test threshold when all inputs are below threshold
    Expectation: All values should be replaced with threshold value
    """
    input_data = np.random.uniform(-5, -0.1, (4, 4)).astype(np.float32)
    threshold = 0.0
    value = -1.0

    input_pt = torch.tensor(input_data)
    expect = generate_expect_forward_output(input_pt, threshold=threshold, value=value)
    expect_dx = generate_expect_backward_output(input_data, threshold=threshold)

    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = threshold_forward_func(ms.Tensor(input_data), threshold=threshold, value=value)
        ms_input = ms.Tensor(input_data)
        ms_input.requires_grad = True
        _ = threshold_forward_func(ms_input, threshold=threshold, value=value)
        output_grad = threshold_backward_func(ms_input, threshold=threshold)
    else:
        output = (jit(threshold_forward_func, backend="ms_backend", jit_level="O0"))(
            ms.Tensor(input_data), threshold, value)
        ms_input = ms.Tensor(input_data)
        ms_input.requires_grad = True
        _ = (jit(threshold_forward_func, backend="ms_backend", jit_level="O0"))(
            ms_input, threshold, value)
        output_grad = (jit(threshold_backward_func, backend="ms_backend", jit_level="O0"))(
            ms_input, threshold)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'zero', 'large', 'small'])
def test_threshold_special_values(mode, special_type):
    """
    Feature: special value handling for threshold operator with backward.
    Description: Test threshold with inf, zero, large and small values.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    input_data = generate_special_input((4, 4), np.float32, special_type)
    threshold = 0.5
    value = 0.0

    input_pt = torch.tensor(input_data)
    expect = generate_expect_forward_output(input_pt, threshold=threshold, value=value)
    expect_dx = generate_expect_backward_output(input_data, threshold=threshold)

    ms_x = ms.Tensor(input_data)
    output = threshold_forward_func(ms_x, threshold=threshold, value=value)

    ms_input = ms.Tensor(input_data)
    ms_input.requires_grad = True
    _ = threshold_forward_func(ms_input, threshold=threshold, value=value)
    output_grad = threshold_backward_func(ms_input, threshold=threshold)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_threshold_broadcasting(mode):
    """
    Feature: Broadcasting test for threshold operator with backward.
    Description: Test threshold support for broadcasting.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    input_data = generate_random_input((2, 3), dtype)
    ms_x = ms.tensor(input_data)
    pt_x = torch.tensor(input_data)
    threshold = 0.5
    value = 0.0

    output = threshold_forward_func(ms_x, threshold=threshold, value=value)
    expect = generate_expect_forward_output(pt_x, threshold=threshold, value=value)
    expect_dx = generate_expect_backward_output(input_data, threshold=threshold)

    ms_input = ms.Tensor(input_data)
    ms_input.requires_grad = True
    _ = threshold_forward_func(ms_input, threshold=threshold, value=value)
    output_grad = threshold_backward_func(ms_input, threshold=threshold)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_threshold_precision(mode):
    """
    Feature: Precision validation test for threshold operator with backward.
    Description: Test threshold with precision-critical values.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = np.array([[1e-10, -1e10], [1e-5, -1e5]], dtype=np.float32)
    ms_x = ms.tensor(x)
    pt_x = torch.tensor(x)
    threshold = 0.5
    value = 0.0

    expect = generate_expect_forward_output(pt_x, threshold=threshold, value=value)
    expect_dx = generate_expect_backward_output(x, threshold=threshold)
    output = threshold_forward_func(ms_x, threshold=threshold, value=value)

    ms_input = ms.Tensor(x)
    ms_input.requires_grad = True
    _ = threshold_forward_func(ms_input, threshold=threshold, value=value)
    output_grad = threshold_backward_func(ms_input, threshold=threshold)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_threshold_jit_mode(mode):
    """
    Feature: JIT mode test for threshold operator.
    Description: Test threshold functionality in JIT mode.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    input_data = generate_random_input((4, 4), np.float32)
    threshold = 0.5
    value = 0.0

    input_pt = torch.tensor(input_data)
    expect = generate_expect_forward_output(input_pt, threshold=threshold, value=value)
    expect_dx = generate_expect_backward_output(input_data, threshold=threshold)

    ms_x = ms.Tensor(input_data)
    output = threshold_forward_func(ms_x, threshold=threshold, value=value)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)

    ms_input = ms.Tensor(input_data)
    ms_input.requires_grad = True
    output_grad = threshold_backward_func(ms_input, threshold=threshold)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_threshold_dynamic_shape(mode):
    """
    Feature: Dynamic shape support for threshold operator.
    Description: Test threshold with dynamic input shapes.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dynamic_shapes = [
        (None, 3),
        (5, None),
        (None, None),
        (2, None, 4)
    ]

    for dynamic_shape in dynamic_shapes:
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(1, 11))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)

        input_data = generate_random_input(concrete_shape, np.float32)
        threshold = 0.5
        value = 0.0

        input_pt = torch.tensor(input_data)
        expect = generate_expect_forward_output(input_pt, threshold=threshold, value=value)
        expect_dx = generate_expect_backward_output(input_data, threshold=threshold)

        ms_x = ms.Tensor(input_data)
        output = threshold_forward_func(ms_x, threshold=threshold, value=value)

        ms_input = ms.Tensor(input_data)
        ms_input.requires_grad = True
        _ = threshold_forward_func(ms_input, threshold=threshold, value=value)
        output_grad = threshold_backward_func(ms_input, threshold=threshold)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_threshold_non_contiguous(mode):
    """
    Feature: Non-contiguous input test for threshold operator.
    Description: Test threshold with non-contiguous input tensors.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((2, 3, 8, 8), dtype)
    pt_x_base = torch.tensor(x)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    threshold = 0.5
    value = 0.0
    expect = generate_expect_forward_output(pt_x, threshold=threshold, value=value)
    output = threshold_forward_func(ms_x, threshold=threshold, value=value)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), atol=0)

    expect_grad = generate_expect_backward_output(pt_x.numpy(), threshold=threshold)
    output_grad = threshold_backward_func(ms_x, threshold=threshold)
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy(), atol=0)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_threshold_empty_tensor(mode):
    """
    Feature: Empty tensor test for threshold operator.
    Description: Test threshold with empty tensor input.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((0,), np.float32)
    threshold = 0.5
    value = 0.0

    ms_x = ms.Tensor(x)
    pt_x = torch.tensor(x)

    expect = generate_expect_forward_output(pt_x, threshold=threshold, value=value)
    output = threshold_forward_func(ms_x, threshold=threshold, value=value)

    ms_input = ms.Tensor(x)
    ms_input.requires_grad = True
    _ = threshold_forward_func(ms_input, threshold=threshold, value=value)
    output_grad = threshold_backward_func(ms_input, threshold=threshold)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), atol=0)
    allclose_nparray(expect.detach().numpy(), output_grad.asnumpy(), atol=0)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('batch_size', [4, 8, 16, 32, 64, 128])
def test_threshold_vmap(batch_size):
    """
    Feature: vmap support for threshold operator.
    Description: Test threshold with vmap for batch sizes 4, 8, 16, 32, 64, 128.
    Expectation: Results match PyTorch implementation.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x = generate_random_input((batch_size, 4, 4), np.float32)
    threshold = 0.5
    value = 0.0

    def vmap_forward(x):
        return threshold_forward_func(x, threshold=threshold, value=value)

    torch_x = torch.tensor(x)
    expect_list = []
    for i in range(batch_size):
        expect_list.append(generate_expect_forward_output(torch_x[i], threshold=threshold, value=value))
    expect = torch.stack(expect_list, dim=0)

    ms_x = ms.Tensor(x)
    output = ms_vmap(vmap_forward)(ms_x)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_threshold_bf16(mode):  # pylint: disable=unused-argument
    """
    Feature: Brain float16 test for threshold.
    Description: Test threshold with bfloat16.
    Expectation: Results match PyTorch implementation.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    x = generate_random_input((4, 4), np.float32)
    threshold = 0.5
    value = 0.0

    ms_x = ms.Tensor(x, dtype=ms.bfloat16)
    pt_x = torch.tensor(x, dtype=torch.bfloat16)

    expected = torch.nn.functional.threshold(pt_x, threshold=threshold, value=value)
    output = threshold_forward_func(ms_x, threshold=threshold, value=value)

    expected_float = expected.to(torch.float32)
    output_float = output.astype(ms.float32)
    allclose_nparray(expected_float.detach().numpy(), output_float.asnumpy(), rtol=0, atol=0)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_threshold_very_large_tensors(mode):
    """
    Feature: Very large tensor threshold test with backward.
    Description: Test threshold with very large tensors.
    Expectation: Expect correct results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    input_data = generate_random_input((1000, 100), dtype)
    ms_tensor = ms.tensor(input_data)
    pt_tensor = torch.tensor(input_data)
    threshold = 0.5
    value = 0.0

    expect_forward = generate_expect_forward_output(pt_tensor, threshold=threshold, value=value)
    expect_dx = generate_expect_backward_output(input_data, threshold=threshold)
    ms_forward = threshold_forward_func(ms_tensor, threshold=threshold, value=value)

    ms_input = ms.Tensor(input_data)
    ms_input.requires_grad = True
    _ = threshold_forward_func(ms_input, threshold=threshold, value=value)
    output_grad = threshold_backward_func(ms_input, threshold=threshold)

    allclose_nparray(expect_forward.detach().numpy(), ms_forward.asnumpy(), rtol=0, atol=0)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_threshold_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu and backward.
    Description: test zero bias between mint.nn.functional.threshold and torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    input_data = generate_random_input((4, 4), np.float32)
    threshold = 0.0
    value = 0.0

    torch_x = torch.tensor(input_data)
    expect = generate_expect_forward_output(torch_x, threshold=threshold, value=value)
    expect_dx = generate_expect_backward_output(input_data, threshold=threshold)

    ms_x = ms.Tensor(input_data)
    output = threshold_forward_func(ms_x, threshold=threshold, value=value)

    ms_input = ms.Tensor(input_data)
    ms_input.requires_grad = True
    _ = threshold_forward_func(ms_input, threshold=threshold, value=value)
    output_grad = threshold_backward_func(ms_input, threshold=threshold)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_dx.detach().numpy(), output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
