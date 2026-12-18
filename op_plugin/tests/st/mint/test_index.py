# flake8: noqa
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
""" index op test case """
import pytest
import numpy as np
import mindspore as ms
from mindspore import jit, mint, vmap
from mindspore.ops.auto_generate.gen_ops_def import index
from tests.utils import test_utils
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch

np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate random input data"""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.randn(*shape).astype(dtype)


def generate_ones_grad(shape, dtype):
    """Generate gradient input with all ones"""
    return np.ones(shape).astype(dtype)


def generate_expect_forward_output(x, indices):
    """Generate expected forward results using PyTorch advanced indexing."""
    if isinstance(indices, (list, tuple)):
        if len(indices) == 1:
            return x[indices[0]]
        return x[tuple(indices)]
    return x[indices]


def generate_expect_backward_output(x, indices, grad):
    """Generate expected input gradient using PyTorch autograd."""
    if x.is_leaf:
        x_leaf = x
        x_leaf.requires_grad_(True)
    else:
        x_leaf = x.detach().clone().requires_grad_(True)

    if x_leaf.grad is not None:
        x_leaf.grad = None

    out = generate_expect_forward_output(x_leaf, indices)
    out.backward(grad)
    return x_leaf.grad


@test_utils.run_with_cell
def index_forward_func(x, indices):
    """MindSpore forward function wrapper."""
    return index(x, indices)


@test_utils.run_with_cell
def index_backward_func(x, indices):
    """MindSpore backward (grad) function wrapper."""
    return ms.grad(index_forward_func, (0,))(x, indices)


KBK_INDEX_FORWARD = jit(index_forward_func, backend="ms_backend", jit_level="O0")
KBK_INDEX_BACKWARD = jit(index_backward_func, backend="ms_backend", jit_level="O0")


def index_forward(mode, x, indices):
    """Index forward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return index_forward_func(x, indices)
    return KBK_INDEX_FORWARD(x, indices)


def index_backward(mode, x, indices):
    """Index backward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return index_backward_func(x, indices)
    return KBK_INDEX_BACKWARD(x, indices)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_std(mode):
    """
    Feature: pyboost function.
    Description: test function index forward.
    Expectation: expect correct result.
    """

    x = generate_random_input((3, 4, 5, 6, 7), np.float64)

    # shape(0,) and shape(0,0,0,0,0,0,0,0,0)
    indices1 = np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int32)
    indices2 = np.array([0, 1, 2], dtype=np.int32)
    indices3 = np.array(([1], [1]), dtype=np.int32)

    ms_indices1 = ms.tensor(indices1)
    ms_indices2 = ms.tensor(indices2)
    ms_indices3 = ms.tensor(indices3)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    output_1 = index_forward(mode, ms.tensor(x), [ms_indices1, ms_indices2])
    output_2 = index_forward(mode, ms.tensor(x), [ms_indices3, ms_indices3, ms_indices2, ms_indices2, ms_indices1])

    pt_indices1 = torch.tensor(indices1)
    pt_indices2 = torch.tensor(indices2)
    pt_indices3 = torch.tensor(indices3)

    torch_x = torch.tensor(x)
    expect_1 = generate_expect_forward_output(
        torch_x, [pt_indices1, pt_indices2]
    )
    expect_2 = generate_expect_forward_output(
        torch_x, [pt_indices3, pt_indices3, pt_indices2, pt_indices2,
                  pt_indices1]
    )

    allclose_nparray(expect_1.detach().numpy(), output_1.asnumpy())
    allclose_nparray(expect_2.detach().numpy(), output_2.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_index_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for index operator.
    Description: test index with various dtypes.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4, 5), dtype)
    indices = np.array([[0, 1], [1, 2]], dtype=np.int32)
    ms_indices = ms.tensor(indices)

    output = index_forward(mode, ms.tensor(x), [ms_indices])

    pt_indices = torch.tensor(indices)
    expect = generate_expect_forward_output(torch.tensor(x), [pt_indices])

    allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_single_index(mode):
    """
    Feature: single index for index operator.
    Description: test index with a single index tensor.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((5, 6, 7), np.float32)
    indices = np.array([0, 2, 4], dtype=np.int32)
    ms_indices = ms.tensor(indices)

    output = index_forward(mode, ms.tensor(x), [ms_indices])

    pt_indices = torch.tensor(indices)
    expect = generate_expect_forward_output(torch.tensor(x), [pt_indices])

    allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_non_contiguous(mode):
    """
    Feature: non-contiguous input support for index operator.
    Description: test index with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((3, 4, 5), dtype)
    pt_x_base = torch.tensor(x, dtype=torch.float32)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    indices = np.array([0, 2], dtype=np.int32)
    ms_indices = ms.tensor(indices)
    pt_indices = torch.tensor(indices)

    # Forward test
    expect = generate_expect_forward_output(pt_x, [pt_indices])
    output = index_forward(mode, ms_x, [ms_indices])
    allclose_nparray(expect.detach().numpy(), output.asnumpy())

    # Backward test
    grad = np.ones(expect.shape, dtype=dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(
        pt_x, [pt_indices], torch_grad
    )
    output_grad = index_backward(mode, ms_x, [ms_indices])
    allclose_nparray(expect_grad.detach().numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_empty_tensor(mode):
    """
    Feature: empty tensor support for index operator.
    Description: test index with empty tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Test cases with empty tensors
    test_cases = [
        ((0, 3), [np.array([], dtype=np.int32)]),  # Empty input
        ((3, 0), [np.array([0, 1], dtype=np.int32)]),  # Empty dim
        ((3, 4), [np.array([], dtype=np.int32)]),  # Empty index
    ]

    for shape, indices_list in test_cases:
        x = generate_random_input(shape, np.float32)

        ms_indices = [ms.tensor(idx) for idx in indices_list]
        pt_x = torch.tensor(x, requires_grad=True, dtype=torch.float32)
        pt_indices = [torch.tensor(idx) for idx in indices_list]

        # Forward test
        expect = generate_expect_forward_output(pt_x, [pt_indices[0]])

        output = index_forward(mode, ms.tensor(x), ms_indices)

        assert output.shape == expect.shape
        allclose_nparray(expect.detach().numpy(), output.asnumpy())

        # Backward test
        grad = np.ones(expect.shape, dtype=np.float32)
        torch_grad = torch.tensor(grad, dtype=torch.float32)
        expect_grad = generate_expect_backward_output(
            pt_x, [pt_indices[0]], torch_grad
        )
        output_grad = index_backward(mode, ms.tensor(x), ms_indices)
        allclose_nparray(expect_grad.numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int32, np.int64
])
def test_index_extended_dtype_coverage(mode, dtype):
    """
    Feature: extended dtype coverage for index operator.
    Description: test index with various dtypes including integers.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((3, 4, 5), dtype)
    indices = np.array([[0, 1], [1, 2]], dtype=np.int32)
    ms_indices = ms.tensor(indices)

    torch_dtype_map = {
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64
    }
    torch_x = torch.tensor(x,
                           dtype=torch_dtype_map.get(dtype,
                                                     torch.float32))
    pt_indices = torch.tensor(indices)
    expect = generate_expect_forward_output(torch_x, [pt_indices])

    output = index_forward(mode, ms.tensor(x), [ms_indices])

    allclose_nparray(expect.detach().numpy(), output.asnumpy())

    # Test backward only for float types
    if np.issubdtype(dtype, np.floating) and dtype != np.float16:
        grad = generate_ones_grad(expect.shape, dtype)
        torch_grad = torch.tensor(grad, dtype=torch_dtype_map[dtype])
        expect_grad = generate_expect_backward_output(
            torch_x, [pt_indices], torch_grad
        )
        output_grad = index_backward(mode, ms.tensor(x), [ms_indices])
        allclose_nparray(expect_grad.detach().numpy(),
                         output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('test_case', [
    ((5,), [np.array([0, 2, 4], dtype=np.int32)]),  # 1D
    ((3, 4), [np.array([0, 2], dtype=np.int32)]),  # 2D
    ((2, 3, 4), [np.array([0, 1], dtype=np.int32)]),  # 3D
    ((2, 3, 4, 5), [np.array([0], dtype=np.int32)]),  # 4D
    ((2, 2, 3, 4, 5), [np.array([1], dtype=np.int32)]),  # 5D
])
def test_index_dimensions(mode, test_case):
    """
    Feature: dimension coverage for index operator.
    Description: test index with 1D to 5D inputs.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape, indices_list = test_case
    dtype = np.float32
    x = generate_random_input(shape, dtype)
    torch_x = torch.tensor(x, dtype=torch.float32, requires_grad=True)

    ms_indices = [ms.tensor(idx) for idx in indices_list]
    pt_indices = [torch.tensor(idx) for idx in indices_list]

    # Forward test
    expect = generate_expect_forward_output(torch_x, [pt_indices[0]])
    output = index_forward(mode, ms.tensor(x), ms_indices)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())

    # Backward test
    grad = generate_ones_grad(expect.shape, dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, [pt_indices[0]], torch_grad
    )
    output_grad = index_backward(mode, ms.tensor(x), ms_indices)
    allclose_nparray(expect_grad.numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_negative_indices(mode):
    """
    Feature: negative index support for index operator.
    Description: test index with negative indices.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((5, 6, 7), dtype)
    # Test negative indices
    indices = np.array([-1, -2, 0], dtype=np.int32)
    ms_indices = ms.tensor(indices)
    pt_indices = torch.tensor(indices)

    torch_x = torch.tensor(x, dtype=torch.float32, requires_grad=True)

    # Forward test
    expect = generate_expect_forward_output(torch_x, [pt_indices])
    output = index_forward(mode, ms.tensor(x), [ms_indices])

    allclose_nparray(expect.detach().numpy(), output.asnumpy())

    # Backward test
    grad = generate_ones_grad(expect.shape, dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, [pt_indices], torch_grad
    )
    output_grad = index_backward(mode, ms.tensor(x), [ms_indices])
    allclose_nparray(expect_grad.numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_multiple_indices(mode):
    """
    Feature: multiple indices for index operator.
    Description: test index with multiple index tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((4, 5, 6), dtype)

    # Multiple indices
    indices1 = np.array([0, 2], dtype=np.int32)
    indices2 = np.array([1, 3], dtype=np.int32)

    ms_indices = [ms.tensor(indices1), ms.tensor(indices2)]
    pt_indices1 = torch.tensor(indices1)
    pt_indices2 = torch.tensor(indices2)

    torch_x = torch.tensor(x, dtype=torch.float32, requires_grad=True)

    # Forward test
    expect = generate_expect_forward_output(
        torch_x, [pt_indices1, pt_indices2]
    )
    output = index_forward(mode, ms.tensor(x), ms_indices)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())

    # Backward test
    grad = generate_ones_grad(expect.shape, dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, [pt_indices1, pt_indices2], torch_grad
    )
    output_grad = index_backward(mode, ms.tensor(x), ms_indices)
    allclose_nparray(expect_grad.numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32])
def test_index_vmap(mode, batch_size):
    """
    Feature: vmap support for index operator.
    Description: test index with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # Prepare batch data (batch_size, 3, 4)
    x = generate_random_input((batch_size, 3, 4), np.float32)
    row_index = int(np.random.randint(0, 3))
    col_index = int(np.random.randint(0, 4))

    ms_x = ms.Tensor(x)
    ms_row = ms.Tensor(np.array(row_index, dtype=np.int32))
    ms_col = ms.Tensor(np.array(col_index, dtype=np.int32))

    # Use vmap for batch processing.
    # Only map Tensor input and keep indices static.
    def single_index_func(x_item):
        """Helper function."""
        return index_forward_func(x_item, [ms_row, ms_col])

    vmap_index = vmap(single_index_func, in_axes=0)
    if mode == 'KBK':
        vmap_index = jit(vmap_index, backend="ms_backend", jit_level="O0")
    output = vmap_index(ms_x)

    # Compute expected output using PyTorch
    torch_x = torch.tensor(x)
    expect = torch_x[:, row_index, col_index]
    allclose_nparray(expect.detach().numpy(), output.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_boundary_indices(mode):
    """
    Feature: boundary index handling for index operator.
    Description: test index with boundary indices (0 and max).
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((5, 6), dtype)

    # Boundary indices: first and last
    indices = np.array([0, 4], dtype=np.int32)
    ms_indices = ms.tensor(indices)
    pt_indices = torch.tensor(indices)

    torch_x = torch.tensor(x, dtype=torch.float32, requires_grad=True)

    # Forward test
    expect = generate_expect_forward_output(torch_x, [pt_indices])
    output = index_forward(mode, ms.tensor(x), [ms_indices])

    allclose_nparray(expect.detach().numpy(), output.asnumpy())

    # Backward test
    grad = generate_ones_grad(expect.shape, dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, [pt_indices], torch_grad
    )
    output_grad = index_backward(mode, ms.tensor(x), [ms_indices])
    allclose_nparray(expect_grad.numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_large_tensors(mode):
    """
    Feature: large tensor index test.
    Description: test index handling of large tensors.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((100, 50), dtype)
    indices = np.array([0, 25, 50, 75, 99], dtype=np.int32)

    ms_indices = ms.tensor(indices)
    pt_indices = torch.tensor(indices)
    torch_x = torch.tensor(x, dtype=torch.float32, requires_grad=True)

    # Forward test
    expect = generate_expect_forward_output(torch_x, [pt_indices])
    output = index_forward(mode, ms.tensor(x), [ms_indices])

    allclose_nparray(expect.detach().numpy(), output.asnumpy())

    # Backward test
    grad = generate_ones_grad(expect.shape, dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, [pt_indices], torch_grad
    )
    output_grad = index_backward(mode, ms.tensor(x), [ms_indices])
    allclose_nparray(expect_grad.numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_repeated_indices(mode):
    """
    Feature: repeated indices for index operator.
    Description: test index with repeated indices.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((5, 6), dtype)

    # Repeated indices
    indices = np.array([0, 1, 1, 2, 2, 2], dtype=np.int32)
    ms_indices = ms.tensor(indices)
    pt_indices = torch.tensor(indices)

    torch_x = torch.tensor(x, dtype=torch.float32, requires_grad=True)

    # Forward test
    expect = generate_expect_forward_output(torch_x, [pt_indices])
    output = index_forward(mode, ms.tensor(x), [ms_indices])

    allclose_nparray(expect.detach().numpy(), output.asnumpy())

    # Backward test
    grad = generate_ones_grad(expect.shape, dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, [pt_indices], torch_grad
    )
    output_grad = index_backward(mode, ms.tensor(x), [ms_indices])
    allclose_nparray(expect_grad.numpy(), output_grad.asnumpy())


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_index_broadcasting_indices(mode):
    """
    Feature: broadcasting indices for index operator.
    Description: test index with broadcasting-compatible indices.
    Expectation: results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    dtype = np.float32
    x = generate_random_input((4, 5, 6), dtype)

    # Broadcasting indices
    indices1 = np.array([[0, 1]], dtype=np.int32)  # (1, 2)
    indices2 = np.array([[1], [2]], dtype=np.int32)  # (2, 1)

    ms_indices = [ms.tensor(indices1), ms.tensor(indices2)]
    pt_indices1 = torch.tensor(indices1)
    pt_indices2 = torch.tensor(indices2)

    torch_x = torch.tensor(x, dtype=torch.float32, requires_grad=True)

    # Forward test
    expect = generate_expect_forward_output(
        torch_x, [pt_indices1, pt_indices2]
    )
    output = index_forward(mode, ms.tensor(x), ms_indices)

    allclose_nparray(expect.detach().numpy(), output.asnumpy())

    # Backward test
    grad = generate_ones_grad(expect.shape, dtype)
    torch_grad = torch.tensor(grad, dtype=torch.float32)
    expect_grad = generate_expect_backward_output(
        torch_x, [pt_indices1, pt_indices2], torch_grad
    )
    output_grad = index_backward(mode, ms.tensor(x), ms_indices)
    allclose_nparray(expect_grad.numpy(), output_grad.asnumpy())
