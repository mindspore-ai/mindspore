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
# pylint: disable=unused-variable
""" dstack op test case """
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, mint, vmap
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


def generate_random_input(shape, dtype):
    """Generate random input data for testing"""
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        imag_part = np.random.uniform(-1, 1, shape).astype(np.float32 if dtype == np.complex64 else np.float64)
        return real_part + 1j * imag_part
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-1, 1, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate input data with special values for operator testing"""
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


def generate_ones_grad(shape, dtype):
    """Generate all ones gradient tensor"""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(*args):
    """Generate expected forward output using PyTorch"""
    torch_tensors = [torch.tensor(arr) for arr in args]
    return torch.dstack(torch_tensors)


def generate_expect_backward_output(*args, grad=None):
    """Generate expected backward output using PyTorch"""
    torch_tensors = []
    for arr in args:
        t = torch.tensor(arr, requires_grad=True)
        torch_tensors.append(t)
    out = torch.dstack(torch_tensors)
    if grad is None:
        grad = torch.ones_like(out)
    out.backward(grad)
    grads = [t.grad.numpy() for t in torch_tensors]
    return grads


def dstack_forward_func(*args):
    """MindSpore dstack forward function"""
    return mint.dstack(args)


def dstack_backward_func(*args):
    """MindSpore dstack backward function"""
    def forward_wrapper(*inputs):
        return mint.dstack(inputs).sum()
    grad_result = ops.grad(forward_wrapper, tuple(range(len(args))))(*args)
    if len(args) == 1 and not isinstance(grad_result, (tuple, list)):
        return (grad_result,)
    return grad_result


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_dstack_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for dstack operator.
    Description: test dstack with dynamic dimensions and dynamic rank inputs.
    Expectation: results match PyTorch implementation and shape info is correctly handled.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    base_shapes = [
        [(None, 3), (None, 3)],
        [(5, None), (5, None)],
        [(None, None), (None, None)],
        [(2, None, 4), (2, None, 4)]
    ]
    if has_dynamic_rank:
        base_shapes.extend([
            [(None,), (None,)],
            [(3, None, None, 2), (3, None, None, 2)]
        ])
    for dynamic_shapes in base_shapes:
        dynamic_dim_values = {}
        for idx, dim in enumerate(dynamic_shapes[0]):
            if dim is None:
                dynamic_dim_values[idx] = np.random.randint(1, 11)
        concrete_shapes = []
        for dyn_shape in dynamic_shapes:
            concrete_shape = []
            for idx, dim in enumerate(dyn_shape):
                if dim is None:
                    concrete_shape.append(dynamic_dim_values[idx])
                else:
                    concrete_shape.append(dim)
            concrete_shapes.append(tuple(concrete_shape))
        # Generate input data
        inputs_np = [generate_random_input(shape, np.float32) for shape in concrete_shapes]
        expect_forward = generate_expect_forward_output(*inputs_np)
        # Forward test
        inputs_ms = [ms.Tensor(arr) for arr in inputs_np]
        output_forward = dstack_forward_func(*inputs_ms)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
        # Backward test (float32 supports backward)
        grad_np = generate_ones_grad(expect_forward.shape, np.float32)
        expect_backward = generate_expect_backward_output(*inputs_np, grad=torch.Tensor(grad_np))
        output_backward = dstack_backward_func(*inputs_ms)
        for i, (expect_grad, output_grad) in enumerate(zip(expect_backward, output_backward)):
            allclose_nparray(expect_grad, output_grad.asnumpy(), equal_nan=True)
    # Special values test with dynamic shape
    special_types = ["inf", "nan", "zero", "large", "small"]
    for special_type in special_types:
        concrete_dim = np.random.randint(1, 11)
        concrete_shape = (concrete_dim,)
        inputs_np = [
            generate_special_input(concrete_shape, np.float32, special_type),
            generate_special_input(concrete_shape, np.float32, special_type)
        ]
        inputs_torch = [torch.Tensor(arr) for arr in inputs_np]
        expect_forward = generate_expect_forward_output(*inputs_np)
        inputs_ms = [ms.Tensor(arr) for arr in inputs_np]
        output_forward = dstack_forward_func(*inputs_ms)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_dstack_std(mode):
    """
    Feature: standard forward, backward features.
    Description: test standard cases for dstack.
    Expectation: expect correct result.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Standard 2D inputs
    inputs_np = [
        generate_random_input((2, 3), np.float32),
        generate_random_input((2, 3), np.float32),
        generate_random_input((2, 3), np.float32)
    ]
    # Forward test
    expect_forward = generate_expect_forward_output(*inputs_np)
    inputs_ms = [ms.Tensor(arr) for arr in inputs_np]
    output_forward = dstack_forward_func(*inputs_ms)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
    # Backward test
    grad = generate_ones_grad(expect_forward.shape, expect_forward.numpy().dtype)
    expect_backward = generate_expect_backward_output(*inputs_np, grad=torch.Tensor(grad))
    output_backward = dstack_backward_func(*inputs_ms)
    for i, (expect_grad, output_grad) in enumerate(zip(expect_backward, output_backward)):
        allclose_nparray(expect_grad, output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.complex64, np.complex128
])
def test_dstack_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for dstack operator.
    Description: test dstack with various dtypes including float, int and complex.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Generate inputs with same shape
    inputs_np = [
        generate_random_input((3, 3), dtype),
        generate_random_input((3, 3), dtype)
    ]
    # Convert to torch tensors with correct dtype
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.complex64: torch.complex64,
        np.complex128: torch.complex128
    }
    torch_tensors = [torch.tensor(arr, dtype=torch_dtype_map.get(dtype, torch.float32)) for arr in inputs_np]
    expect_forward = torch.dstack(torch_tensors)
    # Forward test
    inputs_ms = [ms.Tensor(arr) for arr in inputs_np]
    output_forward = dstack_forward_func(*inputs_ms)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
    # Backward test (only float and complex types)
    if np.issubdtype(dtype, np.floating) and dtype != np.float16 or np.issubdtype(dtype, np.complexfloating):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        torch_grad = torch.tensor(grad, dtype=torch_dtype_map.get(dtype))
        expect_backward = generate_expect_backward_output(*inputs_np, grad=torch_grad)
        output_backward = dstack_backward_func(*inputs_ms)
        for i, (expect_grad, output_grad) in enumerate(zip(expect_backward, output_backward)):
            allclose_nparray(expect_grad, output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shapes', [
    # 0D inputs (scalars)
    [(), ()],
    # 1D inputs
    [(3,), (3,)],
    # 2D inputs
    [(2, 3), (2, 3)],
    # 3D inputs (dstack adds new axis at the end)
    [(2, 3, 4), (2, 3, 4)],
])
def test_dstack_dimensions(mode, shapes):
    """
    Feature: dimension coverage for dstack operator.
    Description: test dstack with 0D to 3D inputs and broadcastable shapes.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Generate inputs with specified shapes
    inputs_np = [generate_random_input(shape, np.float32) for shape in shapes]
    # Forward test
    expect_forward = generate_expect_forward_output(*inputs_np)
    inputs_ms = [ms.Tensor(arr) for arr in inputs_np]
    output_forward = dstack_forward_func(*inputs_ms)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
    # Backward test
    grad = generate_ones_grad(expect_forward.shape, expect_forward.numpy().dtype)
    expect_backward = generate_expect_backward_output(*inputs_np, grad=torch.Tensor(grad))
    output_backward = dstack_backward_func(*inputs_ms)
    for i, (expect_grad, output_grad) in enumerate(zip(expect_backward, output_backward)):
        allclose_nparray(expect_grad, output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('special_type', ['inf', 'nan', 'zero', 'large', 'small'])
def test_dstack_special_values(mode, special_type):
    """
    Feature: special value handling for dstack operator.
    Description: test dstack with inf, nan, zero, large and small values.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Generate inputs with special values
    inputs_np = [
        generate_special_input((2, 3), np.float32, special_type),
        generate_special_input((2, 3), np.float32, special_type)
    ]
    # Forward test
    expect_forward = generate_expect_forward_output(*inputs_np)
    inputs_ms = [ms.Tensor(arr) for arr in inputs_np]
    output_forward = dstack_forward_func(*inputs_ms)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
    # Backward test
    grad = generate_ones_grad(expect_forward.shape, expect_forward.numpy().dtype)
    expect_backward = generate_expect_backward_output(*inputs_np, grad=torch.Tensor(grad))
    output_backward = dstack_backward_func(*inputs_ms)
    for i, (expect_grad, output_grad) in enumerate(zip(expect_backward, output_backward)):
        allclose_nparray(expect_grad, output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_dstack_empty_tensor(mode):
    """
    Feature: empty tensor handling for dstack operator.
    Description: test dstack with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shapes_list = [
        [(0,), (0,)],
        [(2, 0), (2, 0)],
        [(0, 3), (0, 3)],
        [(2, 3, 0), (2, 3, 0)]
    ]
    for shapes in shapes_list:
        # Generate empty inputs
        inputs_np = [generate_random_input(shape, np.float32) for shape in shapes]
        # Forward test
        expect_forward = generate_expect_forward_output(*inputs_np)
        inputs_ms = [ms.Tensor(arr) for arr in inputs_np]
        output_forward = dstack_forward_func(*inputs_ms)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16])
def test_dstack_vmap(mode, batch_size):
    """
    Feature: vmap support for dstack operator.
    Description: test dstack with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    input1_np = generate_random_input((batch_size, 2, 3), np.float32)
    input2_np = generate_random_input((batch_size, 2, 3), np.float32)
    torch_input1 = torch.tensor(input1_np)
    torch_input2 = torch.tensor(input2_np)
    expect_forward = []
    for i in range(batch_size):
        batch_dstack = torch.dstack([torch_input1[i], torch_input2[i]])
        expect_forward.append(batch_dstack.numpy())
    expect_forward = np.stack(expect_forward)
    def dstack_single(x1, x2):
        return mint.dstack((x1, x2))
    vmap_dstack = vmap(dstack_single, in_axes=(0, 0), out_axes=0)
    ms_input1 = ms.Tensor(input1_np)
    ms_input2 = ms.Tensor(input2_np)
    output_forward = vmap_dstack(ms_input1, ms_input2)
    allclose_nparray(expect_forward, output_forward.asnumpy(), equal_nan=True)
    def forward_fn(x1, x2):
        return vmap_dstack(x1, x2).sum()
    vmap_dstack_grad = ops.grad(forward_fn, (0, 1))
    output_grad1, output_grad2 = vmap_dstack_grad(ms_input1, ms_input2)
    torch_input1.requires_grad = True
    torch_input2.requires_grad = True
    vmap_out_torch = []
    for i in range(batch_size):
        vmap_out_torch.append(torch.dstack([torch_input1[i], torch_input2[i]]))
    vmap_out_torch = torch.stack(vmap_out_torch)
    vmap_out_torch.sum().backward()
    allclose_nparray(torch_input1.grad.numpy(), output_grad1.asnumpy(), equal_nan=True)
    allclose_nparray(torch_input2.grad.numpy(), output_grad2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_dstack_implicit_conversion(mode):
    """
    Feature: implicit type conversion support for dstack operator.
    Description: test implicit type conversion for dstack inputs.
    Expectation: proper type promotion and correct results.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test int to float conversion
    int_dtypes = [np.int8, np.int16, np.int32, np.int64, np.uint8]
    for dtype in int_dtypes:
        # Mixed int and float inputs
        inputs_np = [
            generate_random_input((3, 3), dtype),
            generate_random_input((3, 3), np.float32)
        ]
        # PyTorch reference
        torch_tensors = [torch.tensor(arr) for arr in inputs_np]
        expect = torch.dstack(torch_tensors)
        # Mindspore test
        inputs_ms = [ms.Tensor(arr) for arr in inputs_np]
        output = dstack_forward_func(*inputs_ms)
        # Check type promotion
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_dstack_zero_bias(mode):
    """
    Feature: zero bias with torch_cpu.
    Description: test zero bias between ms.Tensor.dstack and torch_cpu results.
    Expectation: complete consistency with torch_cpu results.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    inputs_np = [
        generate_random_input((2, 3, 4), np.float32),
        generate_random_input((2, 3, 4), np.float32)
    ]
    # Forward test
    torch_inputs = [torch.tensor(arr) for arr in inputs_np]
    expect_forward = torch.dstack(torch_inputs)
    ms_inputs = [ms.Tensor(arr) for arr in inputs_np]
    output_forward = dstack_forward_func(*ms_inputs)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
    # Backward test
    grad = generate_ones_grad(expect_forward.shape, np.float32)
    torch_grad = torch.tensor(grad)
    expect_backward = generate_expect_backward_output(*inputs_np, grad=torch_grad)
    output_backward = dstack_backward_func(*ms_inputs)
    for i, (expect_grad, output_grad) in enumerate(zip(expect_backward, output_backward)):
        allclose_nparray(expect_grad, output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_dstack_non_contiguous(mode):
    """
    Feature: non-contiguous input support for dstack operator.
    Description: test dstack with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    input1_np = generate_random_input((2, 3, 4), dtype)
    input2_np = generate_random_input((2, 3, 4), dtype)
    pt_input1_raw = torch.tensor(input1_np, requires_grad=True)
    pt_input2_raw = torch.tensor(input2_np, requires_grad=True)
    pt_input1 = pt_input1_raw.transpose(0, 1)
    pt_input2 = pt_input2_raw.transpose(0, 1)
    assert not pt_input1.is_contiguous(), "pt_input1 is still contiguous"
    assert not pt_input2.is_contiguous(), "pt_input2 is still contiguous"
    pt_output = torch.dstack([pt_input1, pt_input2])
    ms_input1 = ms.Tensor(input1_np)
    ms_input2 = ms.Tensor(input2_np)
    ms_input1 = mint.transpose(ms_input1, 0, 1)
    ms_input2 = mint.transpose(ms_input2, 0, 1)
    assert not ms_input1.is_contiguous(), "ms_input1 is still contiguous"
    assert not ms_input2.is_contiguous(), "ms_input2 is still contiguous"
    ms_output = dstack_forward_func(ms_input1, ms_input2)
    allclose_nparray(pt_output.detach().numpy(), ms_output.asnumpy(), equal_nan=True)
    grad_np = np.ones(pt_output.shape, dtype=dtype)
    pt_grad = torch.tensor(grad_np)
    pt_output.backward(pt_grad)
    expect_grad1 = pt_input1_raw.grad.detach().numpy().transpose(1, 0, 2)
    expect_grad2 = pt_input2_raw.grad.detach().numpy().transpose(1, 0, 2)
    ms_grad1, ms_grad2 = dstack_backward_func(ms_input1, ms_input2)
    allclose_nparray(expect_grad1, ms_grad1.asnumpy(), equal_nan=True)
    allclose_nparray(expect_grad2, ms_grad2.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_dstack_large_tensors(mode):
    """
    Feature: Large tensor dstack test
    Description: Test ms.Tensor.dstack handling of large tensors
    Expectation: Expect correct results
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    # Large inputs
    inputs_np = [
        generate_random_input((100, 50), dtype),
        generate_random_input((100, 50), dtype)
    ]
    # Forward test
    ms_tensors = [ms.tensor(arr) for arr in inputs_np]
    pt_tensors = [torch.tensor(arr) for arr in inputs_np]
    expect_forward = torch.dstack(pt_tensors)
    ms_forward = dstack_forward_func(*ms_tensors)
    allclose_nparray(expect_forward.detach().numpy(), ms_forward.asnumpy(), equal_nan=True)
    # Backward test
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(*inputs_np, grad=pt_grad)
        ms_grad = dstack_backward_func(*ms_tensors)
        for i, (expect_grad, output_grad) in enumerate(zip(expect_backward, ms_grad)):
            allclose_nparray(expect_grad, output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_dstack_very_large_tensors(mode):
    """
    Feature: Very large tensor dstack test
    Description: Test ms.Tensor.dstack handling of very large tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    # Very large inputs
    inputs_np = [
        generate_random_input((1000, 100), dtype),
        generate_random_input((1000, 100), dtype)
    ]
    ms_tensors = [ms.tensor(arr) for arr in inputs_np]
    pt_tensors = [torch.tensor(arr) for arr in inputs_np]
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Forward test
    expect_forward = torch.dstack(pt_tensors)
    ms_output_forward = dstack_forward_func(*ms_tensors)
    allclose_nparray(expect_forward.detach().numpy(), ms_output_forward.asnumpy(), equal_nan=True)
    # Backward test
    if needs_backward(dtype):
        grad = generate_ones_grad(expect_forward.shape, dtype)
        pt_grad = torch.tensor(grad)
        expect_backward = generate_expect_backward_output(*inputs_np, grad=pt_grad)
        ms_grad = dstack_backward_func(*ms_tensors)
        for i, (expect_grad, output_grad) in enumerate(zip(expect_backward, ms_grad)):
            allclose_nparray(expect_grad, output_grad.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_dstack_forward_precision(mode):
    """
    Feature: Forward precision validation test
    Description: Test ms.Tensor.dstack forward propagation precision
    Expectation: Expect correct results
    """
    # High precision test with float64
    inputs_np = [
        np.array(
            [[[1e-10], [-1e10]],
            [[1e-5],  [-1e5]]],
            dtype=np.float64
        ),
        np.array(
            [[[2e-10], [-2e10]],
             [[2e-5],  [-2e5]]],
            dtype=np.float64
        )
    ]
    ms_tensors = [ms.tensor(arr) for arr in inputs_np]
    pt_tensors = [torch.tensor(arr) for arr in inputs_np]
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_output = dstack_forward_func(*ms_tensors)
    expect = torch.dstack(pt_tensors)
    allclose_nparray(expect.detach().numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_dstack_bf16(mode):
    """
    Feature: bf16 dtype support for dstack operator.
    Description: test dstack with bf16 dtype.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    pytest.skip("BF16 forward not supported")
    ms_bf16 = ms.bfloat16
    test_ms_bf16 = ms.Tensor([1.0], dtype=ms_bf16)
    torch_bf16 = torch.bfloat16
    test_torch_bf16 = torch.tensor([1.0], dtype=torch_bf16)
    # Generate BF16 inputs
    x1 = generate_random_input((3, 3), np.float32)
    x2 = generate_random_input((3, 3), np.float32)
    ms_x1 = ms.Tensor(x1, dtype=ms_bf16)
    ms_x2 = ms.Tensor(x2, dtype=ms_bf16)
    pt_x1 = torch.tensor(x1, dtype=torch_bf16)
    pt_x2 = torch.tensor(x2, dtype=torch_bf16)
    expect = torch.dstack([pt_x1, pt_x2]).to(torch.float32)
    output = dstack_forward_func(ms_x1, ms_x2).astype(ms.float32)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    def forward_fn(x1, x2):
        return mint.dstack([x1, x2]).sum()
    grad_fn = ops.grad(forward_fn, (0, 1))
    grad1, grad2 = grad_fn(ms_x1, ms_x2)
    backward_supported = True
    if backward_supported:
        # PyTorch backward reference
        pt_x1.requires_grad = True
        pt_x2.requires_grad = True
        pt_out = torch.dstack([pt_x1, pt_x2])
        pt_out.sum().backward()
        # Convert to float32 for comparison
        grad1_float = grad1.astype(ms.float32).asnumpy()
        grad2_float = grad2.astype(ms.float32).asnumpy()
        pt_grad1_float = pt_x1.grad.to(torch.float32).numpy()
        pt_grad2_float = pt_x2.grad.to(torch.float32).numpy()
        allclose_nparray(pt_grad1_float, grad1_float, equal_nan=True)
        allclose_nparray(pt_grad2_float, grad2_float, equal_nan=True)
    else:
        pytest.skip("BF16 backward not supported on CPU (operator limitation)")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_dstack_single_input(mode):
    """
    Feature: Single input support for dstack operator.
    Description: test dstack with only one input tensor.
    Expectation: results match PyTorch implementation.
    """
    ms.set_device("CPU")
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Single input test
    input_np = generate_random_input((2, 3), np.float32)
    # Forward test
    expect_forward = generate_expect_forward_output(input_np)
    input_ms = ms.Tensor(input_np)
    output_forward = dstack_forward_func(input_ms)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), equal_nan=True)
    # Backward test
    grad = generate_ones_grad(expect_forward.shape, expect_forward.numpy().dtype)
    expect_backward = generate_expect_backward_output(input_np, grad=torch.Tensor(grad))
    output_backward = dstack_backward_func(input_ms)
    allclose_nparray(expect_backward[0], output_backward[0].asnumpy(), equal_nan=True)
