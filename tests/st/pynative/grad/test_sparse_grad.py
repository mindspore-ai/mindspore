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
"""Preserve sparse COO gradients through eager autograd."""
import numpy as np
import pytest
import mindspore as ms
from mindspore import _Function, mint
from mindspore.common._sparse_tensor import COOTensor
from mindspore._c_expression import run_backward
from mindspore.graph.api import _pynative_executor
from tests.mark_utils import arg_mark


@pytest.fixture(autouse=True)
def restore_autograd_context():
    """Restore eager state changed by these custom-gradient regression tests."""
    mode = ms.get_context('mode')
    grad_flag = _pynative_executor.grad_flag()
    try:
        yield
    finally:
        ms.set_context(mode=mode)
        _pynative_executor.set_grad_flag(grad_flag)


class SparseGather(_Function):
    """Gather with the mathematically equivalent uncoalesced COO derivative."""
    last_gradient = None

    @staticmethod
    def forward(ctx, weight, indices):
        ctx.save_for_backward(indices)
        ctx.weight_shape = weight.shape
        return mint.index_select(weight, 0, indices)

    @staticmethod
    def backward(ctx, dout):
        indices, = ctx.saved_tensors
        gradient = COOTensor(mint.unsqueeze(indices, 1), dout, ctx.weight_shape)
        SparseGather.last_gradient = gradient
        return gradient, None


def backward(output, retain_graph=False):
    """Use the existing native eager backward entry and accumulate leaf gradients."""
    run_backward((output,), (mint.ones_like(output),), retain_graph, False, None,
                 allow_unreachable=True, accumulate_grad=True)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
def test_sparse_grad_capture_and_branch_accumulation():
    """
    Feature: Sparse eager gradients.
    Description: Capture repeated-coordinate COO gradients from two graph branches.
    Expectation: The gradient remains COO and its dense value equals the analytical derivative.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    _pynative_executor.set_grad_flag(True)
    indices = ms.Tensor([0, 2, 2], ms.int64)
    weight = ms.Tensor(np.arange(6, dtype=np.float32).reshape(3, 2))

    def function(current):
        return SparseGather.apply(current, indices).sum() + SparseGather.apply(current, indices).sum()

    grad = ms.grad(function)(weight)
    assert isinstance(grad, COOTensor)
    assert grad.is_sparse and grad.sparse_dim() == grad.dense_dim() == 1
    assert grad.shape == (3, 2) and grad.dtype == ms.float32
    np.testing.assert_array_equal(grad.to_dense().asnumpy(), [[2, 2], [0, 0], [4, 4]])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
@pytest.mark.parametrize('mixed_order', ['sparse_sparse', 'sparse_dense', 'dense_sparse'])
def test_sparse_leaf_grad_accumulation(mixed_order):
    """
    Feature: Sparse eager leaf gradient storage.
    Description: Accumulate across backward calls in sparse and mixed dense orders.
    Expectation: Sparse sums retain COO storage and mixed sums use the correct dense gradient.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    _pynative_executor.set_grad_flag(True)
    indices = ms.Tensor([0, 2, 2], ms.int64)
    weight = ms.Tensor(np.arange(6, dtype=np.float32).reshape(3, 2))
    weight._requires_grad = True  # pylint: disable=protected-access
    for kind in mixed_order.split('_'):
        output = SparseGather.apply(weight, indices) if kind == 'sparse' else weight * 2
        backward(output)
    grad = weight._grad  # pylint: disable=protected-access
    if mixed_order == 'sparse_sparse':
        assert isinstance(grad, COOTensor)
        np.testing.assert_array_equal(grad.to_dense().asnumpy(), [[2, 2], [0, 0], [4, 4]])
    else:
        assert isinstance(grad, ms.Tensor)
        np.testing.assert_array_equal(grad.asnumpy(), [[3, 3], [2, 2], [4, 4]])
    weight._grad = None  # pylint: disable=protected-access
    assert weight._grad is None  # pylint: disable=protected-access


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
@pytest.mark.parametrize('weight_shape', [(0, 2), (3, 2), (3, 0)])
def test_empty_hybrid_coo_gradient(weight_shape):
    """
    Feature: Empty hybrid COO gradients.
    Description: Preserve empty coordinates and trailing dense value dimensions.
    Expectation: Shape and dtype remain valid and materializing the COO sum gives zeros.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    indices = ms.Tensor(np.empty((0, 1), np.int64))
    values = ms.Tensor(np.empty((0, weight_shape[1]), np.float32))
    sparse = COOTensor(indices, values, weight_shape)
    assert sparse.sparse_dim() == sparse.dense_dim() == 1
    np.testing.assert_array_equal(sparse.to_dense().asnumpy(), np.zeros(weight_shape, np.float32))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
def test_sparse_grad_through_shared_nonleaf_add():
    """
    Feature: Sparse gradients through nonleaf additions.
    Description: Backpropagate a hybrid COO derivative through weight + weight.
    Expectation: Shared sparse components retain ownership and both branches accumulate correctly.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    _pynative_executor.set_grad_flag(True)
    indices = ms.Tensor([0, 2, 2], ms.int64)
    weight = ms.Tensor(np.arange(6, dtype=np.float32).reshape(3, 2))
    grad = ms.grad(lambda current: SparseGather.apply(current + current, indices).sum())(weight)
    assert isinstance(grad, COOTensor)
    np.testing.assert_array_equal(grad.to_dense().asnumpy(), [[2, 2], [0, 0], [4, 4]])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
def test_sparse_nonleaf_retain_grad():
    """
    Feature: Retained sparse nonleaf gradients.
    Description: Retain and accumulate a hybrid COO derivative over two backward calls.
    Expectation: The retained nonleaf gradient stays COO and accumulates both contributions.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    _pynative_executor.set_grad_flag(True)
    indices = ms.Tensor([0, 2, 2], ms.int64)
    weight = ms.Tensor(np.arange(6, dtype=np.float32).reshape(3, 2))
    weight._requires_grad = True  # pylint: disable=protected-access
    nonleaf = weight + weight
    nonleaf._retain_grad()  # pylint: disable=protected-access
    output = SparseGather.apply(nonleaf, indices)
    backward(output, retain_graph=True)
    backward(output)
    assert isinstance(nonleaf._grad, COOTensor)  # pylint: disable=protected-access
    np.testing.assert_array_equal(nonleaf._grad.to_dense().asnumpy(), [[2, 2], [0, 0], [4, 4]])  # pylint: disable=protected-access
    np.testing.assert_array_equal(weight._grad.to_dense().asnumpy(), [[4, 4], [0, 0], [8, 8]])  # pylint: disable=protected-access


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
def test_sparse_python_gradient_hook():
    """
    Feature: Sparse Python gradient hooks.
    Description: Read and return an actual COO gradient in a leaf tensor hook.
    Expectation: The replacement remains COO and its values affect the stored gradient.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    _pynative_executor.set_grad_flag(True)
    indices = ms.Tensor([0, 2, 2], ms.int64)
    weight = ms.Tensor(np.arange(6, dtype=np.float32).reshape(3, 2))
    weight._requires_grad = True  # pylint: disable=protected-access
    seen = []

    def hook(gradient):
        assert isinstance(gradient, COOTensor)
        seen.append(gradient.shape)
        return COOTensor(gradient.indices, gradient.values * 3, gradient.shape)

    handle = weight.register_hook(hook)
    backward(SparseGather.apply(weight, indices))
    handle.remove()
    assert seen == [(3, 2)]
    np.testing.assert_array_equal(weight._grad.to_dense().asnumpy(), [[3, 3], [0, 0], [6, 6]])  # pylint: disable=protected-access


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
def test_sparse_leaf_gradient_owns_components():
    """
    Feature: Sparse leaf gradient ownership.
    Description: Mutate the COO object returned by backward after leaf storage is populated.
    Expectation: Both stored coordinate and value tensors retain their original data.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    _pynative_executor.set_grad_flag(True)
    indices = ms.Tensor([0, 2, 2], ms.int64)
    weight = ms.Tensor(np.arange(6, dtype=np.float32).reshape(3, 2))
    weight._requires_grad = True  # pylint: disable=protected-access
    backward(SparseGather.apply(weight, indices))
    stored = weight._grad  # pylint: disable=protected-access
    returned = SparseGather.last_gradient
    returned.values.add_(99)
    returned.indices.add_(1)
    np.testing.assert_array_equal(stored.indices.asnumpy(), [[0], [2], [2]])
    np.testing.assert_array_equal(stored.values.asnumpy(), np.ones((3, 2), np.float32))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
@pytest.mark.parametrize('wrong_shape,wrong_dtype', [((4, 2), ms.float32), ((3, 2), ms.float16)])
def test_sparse_grad_assignment_validates_metadata(wrong_shape, wrong_dtype):
    """
    Feature: Sparse gradient assignment.
    Description: Assign COO gradients whose dense shape or value dtype differs from the leaf.
    Expectation: Assignment raises before storing an incompatible sparse gradient.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    indices = ms.Tensor([[0], [2]], ms.int64)
    weight = ms.Tensor(np.zeros((3, 2), np.float32))
    incompatible = COOTensor(indices, ms.Tensor(np.ones((2, 2)), wrong_dtype), wrong_shape)
    with pytest.raises(RuntimeError, match='Sparse gradient dtype and dense shape'):
        weight._grad = incompatible  # pylint: disable=protected-access
    assert weight._grad is None  # pylint: disable=protected-access


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
def test_sparse_grad_repeated_coordinates_exceed_dense_elements():
    """
    Feature: Uncoalesced sparse gradients.
    Description: Return more repeated row coordinates than the number of logical dense elements.
    Expectation: Repeated coordinates remain valid and their values accumulate into the correct derivative.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    _pynative_executor.set_grad_flag(True)
    indices = ms.Tensor([0, 2, 2, 2, 2, 2, 2], ms.int64)
    weight = ms.Tensor(np.arange(6, dtype=np.float32).reshape(3, 2))
    gradient = ms.grad(lambda current: SparseGather.apply(current, indices).sum())(weight)
    assert isinstance(gradient, COOTensor) and gradient.indices.shape == (7, 1)
    np.testing.assert_array_equal(gradient.to_dense().asnumpy(), [[1, 1], [0, 0], [6, 6]])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
@pytest.mark.parametrize('tensor_scale', [False, True])
def test_sparse_grad_through_nonleaf_multiplication(tensor_scale):
    """
    Feature: Sparse gradients through nonleaf multiplication.
    Description: Propagate hybrid COO derivatives through scalar or same-shape dense scaling.
    Expectation: The leaf derivative retains COO layout and multiplies values at the stored coordinates.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    _pynative_executor.set_grad_flag(True)
    indices = ms.Tensor([0, 2, 2], ms.int64)
    weight = ms.Tensor(np.arange(6, dtype=np.float32).reshape(3, 2))
    scale = ms.Tensor(np.arange(1, 7, dtype=np.float32).reshape(3, 2)) if tensor_scale else 2
    gradient = ms.grad(lambda current: SparseGather.apply(current * scale, indices).sum())(weight)
    assert isinstance(gradient, COOTensor)
    expected = [[1, 2], [0, 0], [10, 12]] if tensor_scale else [[2, 2], [0, 0], [4, 4]]
    np.testing.assert_array_equal(gradient.to_dense().asnumpy(), expected)
