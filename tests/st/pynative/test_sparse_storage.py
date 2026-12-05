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
"""Sparse Tensor storage construction, replacement and lifetime contracts."""
# pylint: disable=protected-access
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import Tensor
from tests.st.pynative.test_unified_sparse_tensor import mark, pair, assert_tensor


@pytest.fixture(autouse=True, scope='module')
def cpu_pynative():
    """Use the backend supported by the current sparse kernels."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device('CPU')


@mark
@pytest.mark.parametrize('layout', ['coo', 'csr'])
def test_storage_replacement_preserves_old_component_views(layout):
    """
    Feature: complete sparse storage replacement.
    Description: Replace sparse components while retaining views of the old allocation.
    Expectation: Tensor identity stays stable and old views retain their original values.
    """
    sparse, reference = pair()
    if layout == 'csr':
        sparse = sparse.to_sparse_csr()
        reference = reference.to_sparse_csr()
    old_values = sparse._values() if layout == 'coo' else sparse.values()
    old_indices = sparse._indices() if layout == 'coo' else sparse.col_indices()
    values_before = old_values.asnumpy().copy()
    indices_before = old_indices.asnumpy().copy()
    device_before = sparse.device
    identity = id(sparse)
    assert sparse.zero_() is sparse
    reference.zero_()
    assert id(sparse) == identity and sparse.device == device_before
    assert_tensor(sparse, reference)
    np.testing.assert_array_equal(old_values.asnumpy(), values_before)
    np.testing.assert_array_equal(old_indices.asnumpy(), indices_before)


@mark
@pytest.mark.parametrize('layout', ['coo', 'csr'])
def test_sparse_storage_failed_copy_preserves_destination(layout):
    """
    Feature: sparse storage replacement failure.
    Description: Reject copying a sparse source with a different layout.
    Expectation: Destination metadata, values and layout remain unchanged.
    """
    sparse, reference = pair()
    source = ms.sparse_coo_tensor([[0], [0]], [7.], (4, 5))
    if layout == 'csr':
        sparse = sparse.to_sparse_csr()
        reference = reference.to_sparse_csr()
    else:
        source = source.to_sparse_csr()
    device_before = sparse.device
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        sparse.copy_(source).wait_pipeline()
    assert sparse.device == device_before
    assert_tensor(sparse, reference)


@mark
@pytest.mark.parametrize('layout', ['coo', 'csr'])
def test_empty_storage_device_and_pickle(layout):
    """
    Feature: sparse metadata without stored values.
    Description: Serialize an empty sparse Tensor and inspect its device and shape.
    Expectation: Empty components preserve dtype, device and logical dimensions.
    """
    import pickle
    sparse = ms.sparse_coo_tensor(Tensor(np.empty((2, 0), np.int64)),
                                  Tensor(np.empty(0, np.float32)), (0, 3))
    if layout == 'csr':
        sparse = sparse.to_sparse_csr()
    restored = pickle.loads(pickle.dumps(sparse))
    assert restored.device == sparse.device == 'CPU'
    assert restored.layout == sparse.layout and restored.dtype == ms.float32
    assert restored.shape == (0, 3) and restored._nnz() == 0
    assert restored.sparse_dim() == 2 and restored.dense_dim() == 0
    assert restored.to_dense().shape == (0, 3)


@mark
@pytest.mark.parametrize('case', ['coo_nnz', 'coo_dense_tail', 'csr_pointer', 'csr_nnz', 'csr_index_dtype'])
def test_sparse_constructor_rejects_inconsistent_storage(case):
    """
    Feature: sparse constructor validates storage before exposing Tensor.
    Description: Disable index-content validation and provide inconsistent component metadata.
    Expectation: Shape and index-type checks still reject invalid storage.
    """
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        if case == 'coo_nnz':
            ms.sparse_coo_tensor([[0, 1]], [1.], (2,), check_invariants=False)
        elif case == 'coo_dense_tail':
            ms.sparse_coo_tensor([[0]], [[1., 2.]], (2, 3), check_invariants=False)
        elif case == 'csr_pointer':
            ms.sparse_csr_tensor([0, 1], [0], [1.], (2, 3), check_invariants=False)
        elif case == 'csr_nnz':
            ms.sparse_csr_tensor([0, 1, 1], [0, 1], [1.], (2, 3), check_invariants=False)
        else:
            ms.sparse_csr_tensor(Tensor([0, 1, 1], ms.int32), Tensor([0], ms.int64),
                                 [1.], (2, 3), check_invariants=False)


@mark
def test_coo_copy_replaces_shape_and_keeps_old_views():
    """
    Feature: COO structural copy updates the complete Tensor state.
    Description: Copy a differently sized COO Tensor while holding old component views.
    Expectation: Shape and stored entries change together; old views remain valid.
    """
    sparse, _ = pair()
    old_values = sparse._values()
    old_values_np = old_values.asnumpy().copy()
    source = ms.sparse_coo_tensor([[0], [0]], [7.], (4, 5))
    reference = torch.sparse_coo_tensor([[0], [0]], [7.], (4, 5))
    assert sparse.copy_(source) is sparse
    assert_tensor(sparse, reference)
    assert sparse.device == source.device
    np.testing.assert_array_equal(old_values.asnumpy(), old_values_np)


@mark
@pytest.mark.parametrize('layout', ['coo', 'csr'])
def test_failed_sparse_shape_preserves_inputs(layout):
    """
    Feature: failed sparse construction has no component-state side effects.
    Description: Build sparse storage with valid components and incompatible logical shape.
    Expectation: Original inputs remain ordinary dense tensors with unchanged values.
    """
    indices = Tensor([[0]], ms.int64) if layout == 'coo' else Tensor([0], ms.int64)
    values = Tensor([1.], ms.float32)
    crow = Tensor([0, 1], ms.int64)
    components = [indices, values] if layout == 'coo' else [crow, indices, values]
    before = [component.asnumpy().copy() for component in components]
    versions = [component._version for component in components]
    assert all(component.layout == ms.strided for component in components)
    with pytest.raises((ValueError, RuntimeError)):
        if layout == 'coo':
            ms.sparse_coo_tensor(indices, values, (2, 3))
        else:
            ms.sparse_csr_tensor(crow, indices, values, (2, 3))
    for component, expected, version in zip(components, before, versions):
        assert component._version == version
        assert component.layout == ms.strided
        np.testing.assert_array_equal(component.asnumpy(), expected)


@mark
@pytest.mark.parametrize('layout', ['coo', 'csr'])
def test_failed_sparse_invariants_preserve_dense_input_behavior(layout):
    """
    Feature: optional sparse content validation has no dense-input side effects.
    Description: Reject out-of-bounds coordinates, then mutate the original values normally.
    Expectation: Input metadata and values stay unchanged on failure; dense inplace behavior is preserved.
    """
    indices = Tensor([[2]], ms.int64) if layout == 'coo' else Tensor([2], ms.int64)
    values = Tensor([1.], ms.float32)
    before = values.asnumpy().copy()
    version = values._version
    control = Tensor([1.], ms.float32)
    control_result = control.add_(1)
    with pytest.raises((ValueError, RuntimeError)):
        if layout == 'coo':
            ms.sparse_coo_tensor(indices, values, (2,), check_invariants=True)
        else:
            ms.sparse_csr_tensor([0, 1, 1], indices, values, (2, 2), check_invariants=True)
    assert values._version == version
    assert values.layout == ms.strided
    np.testing.assert_array_equal(values.asnumpy(), before)
    result = values.add_(1)
    assert (result is values) == (control_result is control)
    np.testing.assert_array_equal(values.asnumpy(), control.asnumpy())


@mark
@pytest.mark.parametrize('check_invariants', [False, True])
@pytest.mark.parametrize('kind', ['batched', 'hybrid'])
def test_csr_factory_keeps_existing_kernel_boundary(kind, check_invariants):
    """
    Feature: storage capability does not imply public operator support.
    Description: Submit batched or hybrid CSR to the existing scalar CSR factory.
    Expectation: Both invariant settings reject the unsupported public input.
    """
    if kind == 'batched':
        crow, col, values, size = [[0, 1, 1]], [[0]], [[1.]], (1, 2, 3)
    else:
        crow, col, values, size = [0, 1, 1], [0], [[1., 2.]], (2, 3, 2)
    with pytest.raises((ValueError, RuntimeError), match='two-dimensional scalar CSR'):
        ms.sparse_csr_tensor(crow, col, values, size, check_invariants=check_invariants)


@mark
@pytest.mark.parametrize('layout', ['coo', 'csr'])
def test_component_views_share_parent_version(layout):
    """
    Feature: sparse component version sharing.
    Description: Mutate returned components and original constructor inputs independently.
    Expectation: Component views share the parent version, matching PyTorch.
    """
    values = Tensor(np.array([2., 3.], np.float32))
    expected_values = torch.tensor([2., 3.])
    if layout == 'coo':
        sparse = ms.sparse_coo_tensor([[0, 1], [1, 0]], values, (2, 2), is_coalesced=True)
        expected = torch.sparse_coo_tensor([[0, 1], [1, 0]], expected_values, (2, 2), is_coalesced=True)
        index, expected_index = sparse.indices(), expected.indices()
    else:
        sparse = ms.sparse_csr_tensor([0, 1, 2], [1, 0], values, (2, 2))
        expected = torch.sparse_csr_tensor([0, 1, 2], [1, 0], expected_values, (2, 2))
        index, expected_index = sparse.col_indices(), expected.col_indices()
    view, expected_view = sparse.values(), expected.values()
    view.add_(1).wait_pipeline()
    expected_view.add_(1)
    assert (sparse._version, view._version, index._version, values._version) == (
        expected._version, expected_view._version, expected_index._version, expected_values._version)
    values.add_(2).wait_pipeline()
    expected_values.add_(2)
    assert (sparse._version, view._version, index._version, values._version) == (
        expected._version, expected_view._version, expected_index._version, expected_values._version)
    assert_tensor(sparse, expected)
    index.copy_(index.clone()).wait_pipeline()
    expected_index.copy_(expected_index.clone())
    assert sparse._version == expected._version == view._version


@mark
@pytest.mark.parametrize('layout', ['coo', 'csr'])
def test_sparse_size_is_method(layout):
    """
    Feature: sparse Tensor size interface.
    Description: Query sparse size without treating the method as an element count.
    Expectation: Method calls match PyTorch while dense size retains its existing contract.
    """
    import inspect
    sparse, expected = pair()
    if layout == 'csr':
        sparse, expected = sparse.to_sparse_csr(), expected.to_sparse_csr()
    assert inspect.ismethod(sparse.size)
    assert not isinstance(sparse.size, int)
    assert sparse.size() == tuple(expected.size())
    assert sparse.size(dim=-1) == expected.size(dim=-1)
    assert sparse.size(np.int64(0)) == expected.size(np.int64(0))
    assert sparse.numel() == expected.numel()
    for dim in (2, -3):
        with pytest.raises(IndexError):
            sparse.size(dim)
    with pytest.raises(TypeError):
        sparse.size(1.0)
    assert Tensor(np.zeros((2, 3), np.float32)).size == 6


@mark
@pytest.mark.parametrize('layout', ['coo', 'csr'])
def test_sparse_queued_fixed_outputs_then_dynamic_output(layout):
    """
    Feature: sparse operations reuse the CPU backend pipeline.
    Description: Chain preallocated outputs, component views and dynamic structure operations.
    Expectation: Consumers observe completed producer data without a per-op future.
    """
    sparse, expected = pair()
    if layout == 'csr':
        sparse, expected = sparse.to_sparse_csr(), expected.to_sparse_csr()
    result, reference = sparse, expected
    for _ in range(8):
        result = ms.mint.neg(result).clone() * 0.5
        reference = torch.neg(reference).clone() * 0.5
    result = result.astype(ms.float64)
    reference = reference.to(torch.float64)
    values = result._values() if layout == 'coo' else result.values()
    reference_values = reference._values() if layout == 'coo' else reference.values()
    np.testing.assert_allclose(values.asnumpy(), reference_values.numpy())
    dense = ms.ops.add(Tensor(np.ones(result.shape, np.float64)), result)
    expected_dense = torch.add(torch.ones(reference.shape, dtype=torch.float64), reference)
    np.testing.assert_allclose(dense.asnumpy(), expected_dense.numpy())
    assert_tensor(result, reference)
    coalesced = result.to_sparse_coo().coalesce()
    assert_tensor(coalesced, reference.to_sparse_coo().coalesce())


@mark
@pytest.mark.parametrize('layout', ['coo', 'csr'])
def test_sparse_async_dense_output_read(layout):
    """
    Feature: asynchronous sparse output synchronization.
    Description: Read a dense result immediately after a chain of queued sparse producers.
    Expectation: asnumpy waits for the ordinary pipeline and returns completed values.
    """
    sparse, reference = pair()
    if layout == 'csr':
        sparse, reference = sparse.to_sparse_csr(), reference.to_sparse_csr()
    for _ in range(8):
        sparse, reference = ms.mint.neg(sparse), torch.neg(reference)
    np.testing.assert_array_equal(sparse.to_dense().asnumpy(), reference.to_dense().numpy())
