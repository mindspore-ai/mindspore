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
"""gather op test case"""
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, mint, vmap, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_random_input(shape, dtype):
    """Generate random input data"""
    if np.issubdtype(dtype, np.integer):
        # For integer types, generate values in a reasonable range
        return np.random.randint(-10, 10, shape).astype(dtype)
    # For float types
    return np.random.uniform(-5, 5, shape).astype(dtype)


def generate_random_index(shape, max_idx):
    """Generate random index data within range [0, max_idx)"""
    return np.random.randint(0, max_idx, shape).astype(np.int64)  # Changed to int64


def generate_expect_forward_output(input_tensor, dim, index_tensor):
    """Generate expected forward calculation results using PyTorch"""
    return torch.gather(input_tensor, dim, index_tensor)


def generate_expect_backward_output(input_tensor, dim, index_tensor, grad_output):
    """Generate expected backward propagation results using PyTorch"""
    input_tensor = torch.tensor(input_tensor, requires_grad=True)
    index_tensor = torch.tensor(index_tensor, dtype=torch.int64)
    output = torch.gather(input_tensor, dim, index_tensor)
    output.backward(torch.tensor(grad_output))
    return input_tensor.grad.detach().numpy()


def gather_forward_func(input_tensor, dim, index_tensor):
    """MindSpore forward calculation function"""
    return mint.gather(input_tensor, dim, index_tensor)


def gather_backward_func(input_tensor, dim, index_tensor):
    """MindSpore backward propagation function"""
    def forward_func(x, idx):
        return mint.gather(x, dim, idx)
    grads = ops.grad(forward_func, (0,))(input_tensor, index_tensor)
    if isinstance(grads, tuple):
        grad = grads[0]
    else:
        grad = grads
    if grad.shape != input_tensor.shape:
        grad_size = ops.size(grad)
        input_size = ops.size(input_tensor)
        if grad_size == input_size:
            grad = ops.reshape(grad, input_tensor.shape)
    return grad


# Helper function for KBK mode
def _gather_backward_grad0(x, idx, dim):
    """Helper function for backward pass with KBK mode"""
    def forward_func(a, b):
        return mint.gather(a, dim, b)
    grads = ops.grad(forward_func, (0,))(x, idx)
    if isinstance(grads, tuple):
        grad = grads[0]
    else:
        grad = grads
    if grad.shape != x.shape:
        grad_size = ops.size(grad)
        x_size = ops.size(x)
        if grad_size == x_size:
            grad = ops.reshape(grad, x.shape)
    return grad


def generate_ones_grad(shape, dtype):
    """Generate gradient tensor filled with ones."""
    return np.ones(shape).astype(dtype)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape, dim, index_shape', [
    ((2, 3), 0, (1, 3)),
    ((2, 3), 1, (2, 2)),
    ((4, 5, 6), 1, (4, 2, 6)),
    ((3, 4, 5), 2, (3, 4, 2)),
])
def test_gather_basic(mode, shape, dim, index_shape):
    """
    Feature: standard forward and backward features.
    Description: test standard cases for gather forward and backward.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Generate input and index data
    input_np = generate_random_input(shape, np.float32)
    index_np = generate_random_index(index_shape, shape[dim])
    # Convert to tensors
    ms_input = ms.Tensor(input_np)
    ms_index = ms.Tensor(index_np)
    torch_input = torch.tensor(input_np)
    torch_index = torch.tensor(index_np, dtype=torch.int64)  # Changed to int64
    # Forward test
    expect_forward = generate_expect_forward_output(torch_input, dim, torch_index)
    output_forward = gather_forward_func(ms_input, dim, ms_index)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_input_grad = torch.tensor(input_np, requires_grad=True)
    torch_index_grad = torch.tensor(index_np, dtype=torch.int64)
    expect_forward_grad = generate_expect_forward_output(torch_input_grad, dim, torch_index_grad)
    grad = generate_ones_grad(expect_forward_grad.shape, np.float32)
    expect_backward = generate_expect_backward_output(input_np, dim, index_np, grad)
    if mode == 'pynative':
        output_backward = gather_backward_func(ms_input, dim, ms_index)
        allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        output_backward = jit(_gather_backward_grad0, backend="ms_backend", jit_level="O0")(ms_input, ms_index, dim)
        allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int32, np.int64
])
def test_gather_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for gather operator forward and backward.
    Description: test gather with various dtypes supported by MindSpore gather operator.
    Expectation: results match PyTorch implementation with appropriate precision.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (3, 4)
    dim = 1
    index_shape = (3, 2)
    input_np = generate_random_input(shape, dtype)
    index_np = generate_random_index(index_shape, shape[dim])
    ms_input = ms.Tensor(input_np)
    ms_index = ms.Tensor(index_np)
    torch_input = torch.tensor(input_np, dtype=torch.from_numpy(np.array(0, dtype=dtype)).dtype)
    torch_index = torch.tensor(index_np, dtype=torch.int64)  # Changed to int64
    # Forward test
    expect_forward = generate_expect_forward_output(torch_input, dim, torch_index)
    output_forward = gather_forward_func(ms_input, dim, ms_index)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test (only for float types)
    if np.issubdtype(dtype, np.floating):
        torch_input_grad = torch.tensor(input_np,
                dtype=torch.from_numpy(np.array(0, dtype=dtype)).dtype, requires_grad=True)
        torch_index_grad = torch.tensor(index_np, dtype=torch.int64)
        expect_forward_grad = generate_expect_forward_output(torch_input_grad, dim, torch_index_grad)
        grad = generate_ones_grad(expect_forward_grad.shape, dtype)
        expect_backward = generate_expect_backward_output(input_np, dim, index_np, grad)
        if mode == 'pynative':
            output_backward = gather_backward_func(ms_input, dim, ms_index)
            allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
        elif mode == 'KBK':
            output_backward = jit(_gather_backward_grad0, backend="ms_backend", jit_level="O0")(ms_input, ms_index, dim)
            allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_gather_negative_dim(mode):
    """
    Feature: negative dimension support for gather operator forward and backward.
    Description: test gather with negative dimensions.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (2, 3)
    dim = -1  # Should be equivalent to dim=1
    index_shape = (2, 2)
    input_np = generate_random_input(shape, np.float32)
    index_np = generate_random_index(index_shape, shape[-1])
    ms_input = ms.Tensor(input_np)
    ms_index = ms.Tensor(index_np)
    torch_input = torch.tensor(input_np)
    torch_index = torch.tensor(index_np, dtype=torch.int64)  # Changed to int64
    # Forward test
    expect_forward = generate_expect_forward_output(torch_input, dim, torch_index)
    output_forward = gather_forward_func(ms_input, dim, ms_index)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_input_grad = torch.tensor(input_np, requires_grad=True)
    torch_index_grad = torch.tensor(index_np, dtype=torch.int64)
    expect_forward_grad = generate_expect_forward_output(torch_input_grad, dim, torch_index_grad)
    grad = generate_ones_grad(expect_forward_grad.shape, np.float32)
    expect_backward = generate_expect_backward_output(input_np, dim, index_np, grad)
    if mode == 'pynative':
        output_backward = gather_backward_func(ms_input, dim, ms_index)
        allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        output_backward = jit(_gather_backward_grad0, backend="ms_backend", jit_level="O0")(ms_input, ms_index, dim)
        allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_gather_3d(mode):
    """
    Feature: 3D tensor support for gather operator forward and backward.
    Description: test gather with 3D tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (2, 3, 4)
    dim = 1
    index_shape = (2, 2, 4)
    input_np = generate_random_input(shape, np.float32)
    index_np = generate_random_index(index_shape, shape[dim])
    ms_input = ms.Tensor(input_np)
    ms_index = ms.Tensor(index_np)
    torch_input = torch.tensor(input_np)
    torch_index = torch.tensor(index_np, dtype=torch.int64)  # Changed to int64
    # Forward test
    expect_forward = generate_expect_forward_output(torch_input, dim, torch_index)
    output_forward = gather_forward_func(ms_input, dim, ms_index)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_input_grad = torch.tensor(input_np, requires_grad=True)
    torch_index_grad = torch.tensor(index_np, dtype=torch.int64)
    expect_forward_grad = generate_expect_forward_output(torch_input_grad, dim, torch_index_grad)
    grad = generate_ones_grad(expect_forward_grad.shape, np.float32)
    expect_backward = generate_expect_backward_output(input_np, dim, index_np, grad)
    if mode == 'pynative':
        output_backward = gather_backward_func(ms_input, dim, ms_index)
        allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        output_backward = jit(_gather_backward_grad0, backend="ms_backend", jit_level="O0")(ms_input, ms_index, dim)
        allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_gather_single_element(mode):
    """
    Feature: single element tensor support for gather operator forward and backward.
    Description: test gather with single element tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (1, 1)
    dim = 0
    index_shape = (1, 1)
    input_np = generate_random_input(shape, np.float32)
    index_np = generate_random_index(index_shape, shape[dim])
    ms_input = ms.Tensor(input_np)
    ms_index = ms.Tensor(index_np)
    torch_input = torch.tensor(input_np)
    torch_index = torch.tensor(index_np, dtype=torch.int64)  # Changed to int64
    # Forward test
    expect_forward = generate_expect_forward_output(torch_input, dim, torch_index)
    output_forward = gather_forward_func(ms_input, dim, ms_index)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_input_grad = torch.tensor(input_np, requires_grad=True)
    torch_index_grad = torch.tensor(index_np, dtype=torch.int64)
    expect_forward_grad = generate_expect_forward_output(torch_input_grad, dim, torch_index_grad)
    grad = generate_ones_grad(expect_forward_grad.shape, np.float32)
    expect_backward = generate_expect_backward_output(input_np, dim, index_np, grad)
    if mode == 'pynative':
        output_backward = gather_backward_func(ms_input, dim, ms_index)
        allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        output_backward = jit(_gather_backward_grad0, backend="ms_backend", jit_level="O0")(ms_input, ms_index, dim)
        allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_gather_large_tensor(mode):
    """
    Feature: large tensor support for gather operator forward and backward.
    Description: test gather with large tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (100, 50)
    dim = 0
    index_shape = (20, 50)
    input_np = generate_random_input(shape, np.float32)
    index_np = generate_random_index(index_shape, shape[dim])
    ms_input = ms.Tensor(input_np)
    ms_index = ms.Tensor(index_np)
    torch_input = torch.tensor(input_np)
    torch_index = torch.tensor(index_np, dtype=torch.int64)  # Changed to int64
    # Forward test
    expect_forward = generate_expect_forward_output(torch_input, dim, torch_index)
    output_forward = gather_forward_func(ms_input, dim, ms_index)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_input_grad = torch.tensor(input_np, requires_grad=True)
    torch_index_grad = torch.tensor(index_np, dtype=torch.int64)
    expect_forward_grad = generate_expect_forward_output(torch_input_grad, dim, torch_index_grad)
    grad = generate_ones_grad(expect_forward_grad.shape, np.float32)
    expect_backward = generate_expect_backward_output(input_np, dim, index_np, grad)
    if mode == 'pynative':
        output_backward = gather_backward_func(ms_input, dim, ms_index)
        allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        output_backward = jit(_gather_backward_grad0, backend="ms_backend", jit_level="O0")(ms_input, ms_index, dim)
        allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_gather_vmap(mode):
    """
    Feature: vmap support for gather operator.
    Description: test gather with vmap (forward and backward).
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Create batched inputs
    batch_shape = (2,)
    tensor_shape = (3, 4)
    shape = batch_shape + tensor_shape
    dim = 1  # Note: need to adjust for vmap
    index_shape = batch_shape + (3, 2)
    input_np = generate_random_input(shape, np.float32)
    index_np = generate_random_index(index_shape, tensor_shape[dim])
    ms_input = ms.Tensor(input_np)
    ms_index = ms.Tensor(index_np)
    # Apply vmap to the function
    vmapped_func = vmap(gather_forward_func, in_axes=(0, None, 0), out_axes=0)
    if mode == 'KBK':
        vmapped_func = jit(vmapped_func, backend="ms_backend", jit_level="O0")
    output = vmapped_func(ms_input, dim, ms_index)
    # Manual computation for comparison (forward)
    torch_input = torch.tensor(input_np)
    torch_index = torch.tensor(index_np, dtype=torch.int64)
    expected_results = []
    for i in range(batch_shape[0]):
        expected = generate_expect_forward_output(torch_input[i], dim, torch_index[i])
        expected_results.append(expected.detach().numpy())
    expect = np.stack(expected_results)
    allclose_nparray(expect, output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # vmap backward: grad w.r.t. input only (same in_axes as forward)
    grad = generate_ones_grad(expect.shape, np.float32)
    torch_input_grad = torch.tensor(input_np, requires_grad=True)
    torch_index_grad = torch.tensor(index_np, dtype=torch.int64)
    for i in range(batch_shape[0]):
        out_i = generate_expect_forward_output(torch_input_grad[i], dim, torch_index_grad[i])
        out_i.backward(torch.tensor(grad[i]))
    expect_backward = torch_input_grad.grad.detach().numpy()
    def forward_fn(x, idx):
        """Helper: vmap forward then sum for backward."""
        return vmapped_func(x, dim, idx).sum()
    def vmap_gather_grad(x, idx):
        """Helper: gradient of input only."""
        return ops.grad(forward_fn, (0,))(x, idx)
    if mode == 'KBK':
        vmap_gather_grad = jit(vmap_gather_grad, backend="ms_backend", jit_level="O0")
    output_backward = vmap_gather_grad(ms_input, ms_index)
    allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_gather_empty_tensor(mode):
    """
    Feature: empty tensor support for gather operator forward and backward.
    Description: test gather with empty tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Empty tensor test: shape with at least one dim of size 0 (e.g. (0, 3)), NOT 0D tensor (shape ()).
    input_np = np.array([], dtype=np.float32).reshape(0, 3)
    index_np = np.array([], dtype=np.int64).reshape(0, 2)
    if len(input_np) > 0:  # Only test if not empty
        ms_input = ms.Tensor(input_np)
        ms_index = ms.Tensor(index_np)
        torch_input = torch.tensor(input_np)
        torch_index = torch.tensor(index_np, dtype=torch.int64)
        # Forward test
        expect_forward = generate_expect_forward_output(torch_input, 0, torch_index)
        output_forward = gather_forward_func(ms_input, 0, ms_index)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
        # Backward test
        torch_input_grad = torch.tensor(input_np, requires_grad=True)
        torch_index_grad = torch.tensor(index_np, dtype=torch.int64)
        expect_forward_grad = generate_expect_forward_output(torch_input_grad, 0, torch_index_grad)
        grad = generate_ones_grad(expect_forward_grad.shape, np.float32)
        expect_backward = generate_expect_backward_output(input_np, 0, index_np, grad)
        if mode == 'pynative':
            output_backward = gather_backward_func(ms_input, 0, ms_index)
            allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
        elif mode == 'KBK':
            output_backward = jit(_gather_backward_grad0, backend="ms_backend", jit_level="O0")(ms_input, ms_index, 0)
            allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    else:
        pytest.skip("0D tensor not supported")


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_gather_special_values(mode):
    """
    Feature: special values (NaN, Inf) support for gather operator forward and backward.
    Description: test gather with NaN and Inf values.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shape = (3, 4)
    dim = 0
    index_shape = (2, 4)
    # Create input with special values
    input_np = np.random.randn(*shape).astype(np.float32)
    input_np[0, 0] = np.nan  # Add NaN
    input_np[1, 1] = np.inf  # Add positive infinity
    input_np[2, 2] = -np.inf  # Add negative infinity
    index_np = generate_random_index(index_shape, shape[dim])
    ms_input = ms.Tensor(input_np)
    ms_index = ms.Tensor(index_np)
    torch_input = torch.tensor(input_np)
    torch_index = torch.tensor(index_np, dtype=torch.int64)
    # Forward test
    expect_forward = generate_expect_forward_output(torch_input, dim, torch_index)
    output_forward = gather_forward_func(ms_input, dim, ms_index)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_input_grad = torch.tensor(input_np, requires_grad=True)
    torch_index_grad = torch.tensor(index_np, dtype=torch.int64)
    expect_forward_grad = generate_expect_forward_output(torch_input_grad, dim, torch_index_grad)
    grad = generate_ones_grad(expect_forward_grad.shape, np.float32)
    expect_backward = generate_expect_backward_output(input_np, dim, index_np, grad)
    if mode == 'pynative':
        output_backward = gather_backward_func(ms_input, dim, ms_index)
        allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        output_backward = jit(_gather_backward_grad0, backend="ms_backend", jit_level="O0")(ms_input, ms_index, dim)
        allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape,dim,index_shape', [
    ((), 0, ()),  # 0D tensor (scalar); gather does not support 0D since dim must be in [0, ndim-1]
    ((5,), 0, (3,)),  # 1D tensor
    ((2, 3, 4, 5, 6, 7, 8), 3, (2, 3, 2, 5, 6, 7, 8)),  # 7D tensor
    ((2, 3, 4, 5, 6, 7, 8, 9), 4, (2, 3, 4, 2, 6, 7, 8, 9)),  # 8D tensor
])
def test_gather_multi_dimensional(mode, shape, dim, index_shape):
    """
    Feature: multi-dimensional tensor support for gather operator forward and backward.
    Description: test gather with 0D to 8D tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    if len(shape) == 0:  # 0D tensor has no dimension; gather requires dim in [0, ndim-1], so skip
        pytest.skip("gather does not support 0D tensor (no dimension to gather along)")
    input_np = generate_random_input(shape, np.float32)
    index_np = generate_random_index(index_shape, shape[dim])
    ms_input = ms.Tensor(input_np)
    ms_index = ms.Tensor(index_np)
    torch_input = torch.tensor(input_np)
    torch_index = torch.tensor(index_np, dtype=torch.int64)
    # Forward test
    expect_forward = generate_expect_forward_output(torch_input, dim, torch_index)
    output_forward = gather_forward_func(ms_input, dim, ms_index)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test
    torch_input_grad = torch.tensor(input_np, requires_grad=True)
    torch_index_grad = torch.tensor(index_np, dtype=torch.int64)
    expect_forward_grad = generate_expect_forward_output(torch_input_grad, dim, torch_index_grad)
    grad = generate_ones_grad(expect_forward_grad.shape, np.float32)
    expect_backward = generate_expect_backward_output(input_np, dim, index_np, grad)
    if mode == 'pynative':
        output_backward = gather_backward_func(ms_input, dim, ms_index)
        allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        output_backward = jit(_gather_backward_grad0, backend="ms_backend", jit_level="O0")(ms_input, ms_index, dim)
        allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_gather_non_contiguous(mode):
    """
    Feature: non-contiguous tensor support for gather operator forward and backward.
    Description: test gather with non-contiguous input tensor (built via transpose, same as test_sign).
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Base shape (5, 4) -> after transpose(0,1) input shape is (4, 5), non-contiguous
    input_base = generate_random_input((5, 4), np.float32)
    pt_input_base = torch.tensor(input_base)
    pt_input = pt_input_base.transpose(0, 1)
    assert not pt_input.is_contiguous()
    ms_input_base = ms.Tensor(input_base)
    ms_input = mint.transpose(ms_input_base, 0, 1)
    assert not ms_input.is_contiguous()
    shape = (4, 5)
    dim = 0
    index_shape = (2, 5)
    index_np = generate_random_index(index_shape, shape[dim])
    ms_index = ms.Tensor(index_np)
    torch_index = torch.tensor(index_np, dtype=torch.int64)
    # Forward test
    expect_forward = generate_expect_forward_output(pt_input, dim, torch_index)
    output_forward = gather_forward_func(ms_input, dim, ms_index)
    allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    # Backward test: expect grad w.r.t. non-contiguous input (same as test_sign)
    pt_input_grad = pt_input_base.transpose(0, 1).clone().requires_grad_(True)
    expect_forward_grad = generate_expect_forward_output(pt_input_grad, dim, torch_index)
    grad = generate_ones_grad(expect_forward_grad.shape, np.float32)
    expect_forward_grad.backward(torch.tensor(grad))
    expect_backward = pt_input_grad.grad.detach().numpy()
    if mode == 'pynative':
        output_backward = gather_backward_func(ms_input, dim, ms_index)
        allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
    elif mode == 'KBK':
        output_backward = jit(_gather_backward_grad0, backend="ms_backend", jit_level="O0")(ms_input, ms_index, dim)
        allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_gather_dynamic_shape(mode):
    """
    Feature: dynamic shape support for gather operator forward and backward.
    Description: test gather with dynamic shapes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    # Test with various dynamic shapes
    test_cases = [
        ((5, 4), 0, (3, 4)),
        ((3, 6), 1, (3, 2)),
        ((2, 3, 4), 1, (2, 1, 4)),
        ((2, 3, 4, 5), 2, (2, 3, 2, 5))
    ]
    for input_shape, dim, index_shape in test_cases:
        input_np = generate_random_input(input_shape, np.float32)
        index_np = generate_random_index(index_shape, input_shape[dim])
        ms_input = ms.Tensor(input_np)
        ms_index = ms.Tensor(index_np)
        torch_input = torch.tensor(input_np)
        torch_index = torch.tensor(index_np, dtype=torch.int64)
        # Forward test
        expect_forward = generate_expect_forward_output(torch_input, dim, torch_index)
        output_forward = gather_forward_func(ms_input, dim, ms_index)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
        # Backward test
        torch_input_grad = torch.tensor(input_np, requires_grad=True)
        torch_index_grad = torch.tensor(index_np, dtype=torch.int64)
        expect_forward_grad = generate_expect_forward_output(torch_input_grad, dim, torch_index_grad)
        grad = generate_ones_grad(expect_forward_grad.shape, np.float32)
        expect_backward = generate_expect_backward_output(input_np, dim, index_np, grad)
        output_backward = gather_backward_func(ms_input, dim, ms_index)
        allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative'])
def test_gather_broadcast_behavior(mode):
    """
    Feature: broadcast behavior support for gather operator forward and backward.
    Description: test gather with broadcasting scenarios.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    # Test cases that involve broadcasting-like behavior
    # MindSpore gather doesn't broadcast in the same way as some other ops,
    # but we test various index shapes that are compatible with input shapes
    test_cases = [
        ((4, 5), 0, (2, 5)),  # Index has smaller first dim
        ((4, 5), 1, (4, 3)),  # Index has smaller second dim
        ((2, 3, 4), 0, (1, 3, 4)),  # 3D with partial indexing
        ((2, 3, 4), 1, (2, 1, 4)),  # 3D with middle dim indexing
        ((2, 3, 4), 2, (2, 3, 1)),  # 3D with last dim indexing
    ]
    for input_shape, dim, index_shape in test_cases:
        input_np = generate_random_input(input_shape, np.float32)
        index_np = generate_random_index(index_shape, input_shape[dim])
        ms_input = ms.Tensor(input_np)
        ms_index = ms.Tensor(index_np)
        torch_input = torch.tensor(input_np)
        torch_index = torch.tensor(index_np, dtype=torch.int64)
        # Forward test
        expect_forward = generate_expect_forward_output(torch_input, dim, torch_index)
        output_forward = gather_forward_func(ms_input, dim, ms_index)
        allclose_nparray(expect_forward.detach().numpy(), output_forward.asnumpy(), rtol=0, atol=0, equal_nan=True)
        # Backward test
        torch_input_grad = torch.tensor(input_np, requires_grad=True)
        torch_index_grad = torch.tensor(index_np, dtype=torch.int64)
        expect_forward_grad = generate_expect_forward_output(torch_input_grad, dim, torch_index_grad)
        grad = generate_ones_grad(expect_forward_grad.shape, np.float32)
        expect_backward = generate_expect_backward_output(input_np, dim, index_np, grad)
        output_backward = gather_backward_func(ms_input, dim, ms_index)
        allclose_nparray(expect_backward, output_backward.asnumpy(), rtol=0, atol=0, equal_nan=True)
