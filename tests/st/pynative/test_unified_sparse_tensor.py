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
"""Unified CPU sparse Tensor contracts; requires the optional sparse bridge V1."""
# PyTorch-compatible sparse accessors intentionally retain their leading underscore.
# pylint: disable=protected-access
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import Tensor, mint
from tests.mark_utils import arg_mark

mark = arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
                card_mark='onecard')


@pytest.fixture(autouse=True, scope='module')
def cpu_pynative():
    """Use the supported backend explicitly on CPU and Ascend hosts alike."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device('CPU')


def inputs(hybrid):
    indices = np.array([[1, 0, 1], [2, 1, 2]], np.int64)
    values = np.arange(1, 13, dtype=np.float32).reshape(3, 2, 2) if hybrid else np.array([2, 0, 4], np.float32)
    size = (2, 3, 2, 2) if hybrid else (2, 3)
    return indices, values, size


def pair(hybrid=False, **kwargs):
    indices, values, size = inputs(hybrid)
    return (ms.sparse_coo_tensor(Tensor(indices), Tensor(values), size, **kwargs),
            torch.sparse_coo_tensor(torch.from_numpy(indices), torch.from_numpy(values), size,
                                    check_invariants=True))


def assert_tensor(actual, expected):
    """Check layout and stored representation as well as logical numeric values."""
    layouts = {torch.strided: ms.strided, torch.sparse_coo: ms.sparse_coo, torch.sparse_csr: ms.sparse_csr}
    assert type(actual) is Tensor  # pylint: disable=unidiomatic-typecheck
    assert actual.layout == layouts[expected.layout]
    dtypes = {torch.float32: ms.float32, torch.float64: ms.float64,
              torch.int32: ms.int32, torch.int64: ms.int64}
    assert actual.dtype == dtypes[expected.dtype]
    assert tuple(actual.shape) == tuple(expected.shape)
    if expected.layout == torch.sparse_coo:
        assert actual._indices().dtype == ms.int64
        assert actual._nnz() == expected._nnz()
        assert actual.is_coalesced() == expected.is_coalesced()
        np.testing.assert_array_equal(actual._indices().asnumpy(), expected._indices().numpy())
        np.testing.assert_allclose(actual._values().asnumpy(), expected._values().numpy(), rtol=1e-5, atol=1e-6)
    elif expected.layout == torch.sparse_csr:
        assert not actual.is_sparse and actual.is_sparse_csr
        assert actual.crow_indices().dtype == dtypes[expected.crow_indices().dtype]
        assert actual.col_indices().dtype == dtypes[expected.col_indices().dtype]
        np.testing.assert_array_equal(actual.crow_indices().asnumpy(), expected.crow_indices().numpy())
        np.testing.assert_array_equal(actual.col_indices().asnumpy(), expected.col_indices().numpy())
        np.testing.assert_allclose(actual.values().asnumpy(), expected.values().numpy(), rtol=1e-5, atol=1e-6)
    else:
        np.testing.assert_allclose(actual.asnumpy(), expected.numpy(), rtol=1e-5, atol=1e-6)


@mark
@pytest.mark.parametrize('hybrid', [False, True])
def test_coo_type_metadata_and_coalesce(hybrid):
    """
    Feature: native sparse representation.
    Description: Exercise native sparse representation through the public Tensor API.
    Expectation: ordinary Tensor and exact COO metadata.
    """
    actual, expected = pair(hybrid)
    assert type(actual) is Tensor  # pylint: disable=unidiomatic-typecheck
    assert actual.is_sparse and not actual.is_sparse_csr
    assert actual.size() == tuple(expected.size())
    assert actual.size(-1) == expected.size(-1)
    assert actual.numel() == expected.numel()
    assert actual.dim() == expected.dim()
    assert actual.sparse_dim() == expected.sparse_dim()
    assert actual.dense_dim() == expected.dense_dim()
    assert 'sparse_coo' in repr(actual) and 'nnz=3' in str(actual)
    assert_tensor(actual, expected)
    with pytest.raises(RuntimeError, match='coalesc'):
        actual.values()
    with pytest.raises(RuntimeError, match='coalesc'):
        actual.indices()
    merged = actual.coalesce()
    assert_tensor(merged, expected.coalesce())
    assert merged.coalesce() is merged
    assert_tensor(merged.to_dense(), expected.to_dense())


@mark
@pytest.mark.parametrize('hybrid', [False, True])
def test_new_resize_mask_add_and_neg(hybrid):
    """
    Feature: required Tensor interfaces.
    Description: Exercise required Tensor interfaces through the public Tensor API.
    Expectation: alias-preserving update and empty resize.
    """
    actual, expected = pair(hybrid)
    assert_tensor(actual.new(actual._indices(), actual._values(), actual.size()),
                  expected.new(expected._indices(), expected._values(), expected.size()))
    empty = actual.new()
    assert empty.resize_as_(actual) is empty
    assert empty._nnz() == 0 and empty.size() == actual.size()
    assert empty.dense_dim() == actual.dense_dim()
    dense_np = np.arange(expected.numel(), dtype=np.float32).reshape(expected.shape)
    dense = Tensor(dense_np)
    reference = torch.from_numpy(dense_np.copy())
    masked = dense.sparse_mask(actual)
    assert_tensor(masked, reference.sparse_mask(expected))
    alias = dense.reshape(dense.shape)
    assert dense.add_(actual, alpha=2) is dense
    reference.add_(expected, alpha=2)
    assert_tensor(dense, reference)
    assert_tensor(alias, reference)
    assert_tensor(-actual, -expected)
    assert_tensor(actual.neg(), expected.neg())


@mark
@pytest.mark.parametrize('hybrid', [False, True])
def test_storage_alias_clone_detach_and_clear(hybrid):
    """
    Feature: component ownership.
    Description: Exercise component ownership through the public Tensor API.
    Expectation: shared views survive structural replacement.
    """
    actual, expected = pair(hybrid)
    clone = actual.clone()
    detached = actual.detach()
    old_values = actual._values()
    old_values.add_(1)
    expected._values().add_(1)
    assert_tensor(actual, expected)
    assert_tensor(detached, expected)
    original, _ = pair(hybrid)
    np.testing.assert_array_equal(clone.to_dense().asnumpy(), original.to_dense().asnumpy())
    saved = old_values.asnumpy().copy()
    assert actual.zero_() is actual
    assert actual._nnz() == 0
    np.testing.assert_array_equal(old_values.asnumpy(), saved)
    assert_tensor(detached, expected)
    assert actual.copy_(clone) is actual
    np.testing.assert_array_equal(actual.to_dense().asnumpy(), clone.to_dense().asnumpy())
    zeros = mint.zeros_like(clone)
    assert zeros.layout == clone.layout and zeros._nnz() == 0


@mark
def test_sparse_to_reuse_and_device_check():
    """
    Feature: sparse Tensor.to without a sparse kernel.
    Description: Request the same options or an unsupported device with a different dtype.
    Expectation: Reuse both components or reject migration before casting.
    """
    source, _ = pair()
    for alias in (source.to(ms.float32), source.to('CPU'), source.to(source)):
        assert alias._indices().data_ptr() == source._indices().data_ptr()
        assert alias._values().data_ptr() == source._values().data_ptr()
    with pytest.raises(TypeError, match='Sparse Tensor device migration'):
        source.to(device='meta', dtype=ms.float64).wait_pipeline()


@mark
def test_sparse_to_independent_storage():
    """
    Feature: sparse Tensor.to with copy=True.
    Description: Copy a COO tensor with and without a dtype conversion.
    Expectation: Both operations preserve the sparse layout and allocate independent components.
    """
    source, expected = pair()
    for dtype, torch_dtype in ((ms.float32, torch.float32), (ms.float64, torch.float64)):
        result = source.to(dtype, copy=True)
        assert_tensor(result, expected.to(torch_dtype, copy=True))
        assert result._indices().data_ptr() != source._indices().data_ptr()
        assert result._values().data_ptr() != source._values().data_ptr()


@mark
@pytest.mark.parametrize('dtype', [ms.float32, ms.float64])
def test_sparse_to_copy_grad(dtype):
    """
    Feature: sparse Tensor.to autograd.
    Description: Differentiate a forced copy and a dtype conversion using a sparse sensitivity.
    Expectation: ToCopy owns the gradient edge for both Clone and Cast implementations.
    """
    indices, values, size = inputs(False)
    source = ms.sparse_coo_tensor(Tensor(indices), Tensor(values + 1.0), size)
    sensitivity, expected = pair()

    def convert(x):
        result = x.to(dtype, copy=True)
        assert result._grad_node.name() == 'ToCopy'
        return result

    grad = ms.ops.GradOperation(sens_param=True)(convert)(source, sensitivity.to(dtype))
    assert_tensor(grad, expected)


@mark
@pytest.mark.parametrize('index_dtype', [np.int32, np.int64])
def test_csr_components_and_conversion(index_dtype):
    """
    Feature: scalar CSR.
    Description: Exercise scalar CSR through the public Tensor API.
    Expectation: correct row/column mapping and index dtype preservation.
    """
    crow = np.array([0, 1, 3], index_dtype)
    col = np.array([1, 0, 2], index_dtype)
    values = np.array([2, 3, 4], np.float32)
    actual = ms.sparse_csr_tensor(Tensor(crow), Tensor(col), Tensor(values), (2, 3), check_invariants=True)
    expected = torch.sparse_csr_tensor(torch.from_numpy(crow), torch.from_numpy(col), torch.from_numpy(values),
                                       size=(2, 3), check_invariants=True)
    assert_tensor(actual, expected)
    assert_tensor(actual.to_dense(), expected.to_dense())
    assert_tensor(actual.to_sparse_coo(), expected.to_sparse_coo())
    assert_tensor(actual.to(ms.float64), expected.to(torch.float64))
    assert_tensor(actual.clone(), expected.clone())
    with pytest.raises(TypeError):
        actual._indices()


@mark
@pytest.mark.parametrize('sparse_dim', [1, 2, 3])
def test_dense_to_hybrid_and_transpose(sparse_dim):
    """
    Feature: dense tails.
    Description: Exercise dense tails through the public Tensor API.
    Expectation: values rank follows requested sparse_dim.
    """
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    actual = Tensor(data).to_sparse(sparse_dim)
    expected = torch.from_numpy(data).to_sparse(sparse_dim)
    assert_tensor(actual, expected)
    if sparse_dim >= 2:
        assert_tensor(actual.transpose(0, 1), expected.transpose(0, 1))


@mark
def test_empty_and_unsupported_layouts():
    """
    Feature: explicit support boundary.
    Description: Exercise explicit support boundary through the public Tensor API.
    Expectation: empty stays sparse and missing kernels fail.
    """
    empty = ms.sparse_coo_tensor(Tensor(np.empty((2, 0), np.int64)), Tensor(np.empty(0, np.float32)), (0, 3))
    assert empty.is_sparse and empty._nnz() == 0
    assert empty.to_dense().shape == (0, 3)
    sparse, _ = pair()
    with pytest.raises((TypeError, RuntimeError), match='sparse|strided|layout'):
        mint.exp(sparse).wait_pipeline()
    with pytest.raises((TypeError, RuntimeError), match='sparse|strided|layout'):
        sparse.reshape((6,)).wait_pipeline()
    with pytest.raises((ValueError, RuntimeError)):
        sparse.sparse_resize_((1, 2), 2, 0)
    assert sparse.shape == (2, 3) and sparse._nnz() == 3


@mark
def test_index_mutation_preserves_explicit_coalesced_flag():
    """
    Feature: index aliases.
    Description: Exercise index aliases through the public Tensor API.
    Expectation: Shared writes leave the stored flag unchanged, matching PyTorch.
    """
    sparse, reference = pair()
    sparse, reference = sparse.coalesce(), reference.coalesce()
    index = sparse.indices()
    new_indices = np.array([[1, 0], [2, 1]], np.int64)
    index.copy_(Tensor(new_indices))
    reference.indices().copy_(torch.from_numpy(new_indices))
    np.testing.assert_array_equal(sparse._indices().asnumpy(), reference._indices().numpy())
    assert reference.is_coalesced()
    assert sparse.is_coalesced() == reference.is_coalesced()
    assert sparse.coalesce() is sparse
    assert reference.coalesce() is reference
    rebuilt = ms.sparse_coo_tensor(index, sparse._values(), sparse.shape, is_coalesced=False)
    expected = torch.sparse_coo_tensor(reference._indices(), reference._values(), reference.shape,
                                     is_coalesced=False)
    assert_tensor(rebuilt.coalesce(), expected.coalesce())


@mark
def test_reconstructed_index_alias_uses_explicit_coalesced_flag():
    """
    Feature: explicit COO coalesced metadata.
    Description: Reconstruct from shared indices after a queued write and validate their contents.
    Expectation: The constructor's explicit flag remains true after pending operations complete.
    """
    sparse, _ = pair()
    sparse = sparse.coalesce()
    index = sparse.indices()
    index.copy_(Tensor(np.array([[0, 1], [0, 1]], np.int64)))
    rebuilt = ms.sparse_coo_tensor(index, sparse._values(), (2, 3),
                                   is_coalesced=True, check_invariants=True)
    assert rebuilt.is_coalesced()
    rebuilt.values().wait_pipeline()
    assert rebuilt.is_coalesced()


@mark
@pytest.mark.parametrize('layout', ['coo', 'csr'])
def test_pickle_roundtrip(layout):
    """
    Feature: lifecycle.
    Description: Exercise lifecycle through the public Tensor API.
    Expectation: serialization preserves layout and components without densifying.
    """
    import pickle
    sparse, reference = pair()
    if layout == 'csr':
        sparse = sparse.to_sparse_csr()
        reference = reference.to_sparse_csr()
    result = pickle.loads(pickle.dumps(sparse))
    assert_tensor(result, reference)


@mark
def test_missing_sparse_plugin_diagnostic():
    """
    Feature: optional ABI.
    Description: Exercise optional ABI through the public Tensor API.
    Expectation: metadata construction works and computation explains the missing plugin.
    """
    import os
    import subprocess
    import sys
    env = os.environ.copy()
    env.pop('MS_OP_PLUGIN_PATH', None)
    script = '''
import mindspore as ms
ms.set_context(mode=ms.PYNATIVE_MODE)
ms.set_device('CPU')
s = ms.sparse_coo_tensor([[0]], [1.], (2,))
assert s.is_sparse and s._nnz() == 1
try:
    s.neg().wait_pipeline()
except RuntimeError as error:
    assert 'sparse bridge V1' in str(error), str(error)
else:
    raise AssertionError('Expected a missing sparse plugin error')
'''
    result = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


@mark
def test_constructor_components_keep_native_inplace_aliases():
    """
    Feature: constructor input storage aliases.
    Description: Mutate the original values and indices after constructing COO.
    Expectation: Parent observes component writes without changing its stored coalesced flag.
    """
    indices = Tensor(np.array([[0, 1], [1, 0]], np.int64))
    values = Tensor(np.array([2, 3], np.float32))
    sparse = ms.sparse_coo_tensor(indices, values, (2, 2), is_coalesced=True)
    values.add_(1)
    np.testing.assert_array_equal(sparse.values().asnumpy(), [3, 4])
    indices.copy_(Tensor(np.array([[1, 0], [0, 1]], np.int64)))
    assert sparse.is_coalesced()
    np.testing.assert_array_equal(sparse.to_dense().asnumpy(), [[0, 4], [3, 0]])


@mark
def test_scalar_coo():
    """
    Feature: zero-dimensional logical COO.
    Description: Coalesce duplicate entries with zero sparse coordinate dimensions.
    Expectation: Scalar logical value and representation match fixed PyTorch.
    """
    indices, values = np.empty((0, 2), np.int64), np.array([2., 3.], np.float32)
    actual = ms.sparse_coo_tensor(Tensor(indices), Tensor(values), ())
    expected = torch.sparse_coo_tensor(torch.from_numpy(indices), torch.from_numpy(values), ())
    assert_tensor(actual.coalesce(), expected.coalesce())
    assert_tensor(actual.to_dense(), expected.to_dense())


@mark
@pytest.mark.parametrize('view_before,construct_from_view', [(True, False), (False, False), (True, True)])
def test_constructor_alias_views_share_storage(view_before, construct_from_view):
    """
    Feature: sparse components share storage with dense views.
    Description: Mutate views created before and after sparse construction, in both alias directions.
    Expectation: Original storage changes through ordinary dense operations; the COO flag stays unchanged.
    """
    indices = Tensor(np.array([[0, 1], [1, 0]], np.int64))
    values = Tensor(np.array([2, 3], np.float32))
    index_view, value_view = indices, values
    if view_before:
        index_view, value_view = indices.reshape((2, 2)), values.reshape((2,))
    sparse = ms.sparse_coo_tensor(index_view if construct_from_view else indices,
                                  value_view if construct_from_view else values, (2, 2), is_coalesced=True)
    if not view_before:
        index_view, value_view = indices.reshape((2, 2)), values.reshape((2,))
    target_indices = indices if construct_from_view else index_view
    target_values = values if construct_from_view else value_view
    target_values.add_(1)
    np.testing.assert_array_equal(sparse.values().asnumpy(), [3, 4])
    target_indices.copy_(Tensor(np.array([[1, 0], [0, 1]], np.int64)))
    assert sparse.is_coalesced()
    np.testing.assert_array_equal(sparse.to_dense().asnumpy(), [[0, 4], [3, 0]])


@mark
def test_noncontiguous_constructor_component_alias():
    """
    Feature: sparse bridge borrows strided component storage.
    Description: Construct hybrid COO from transposed dense values and mutate the base.
    Expectation: Layout conversion reads component strides and preserves shared storage.
    """
    data = np.arange(12, dtype=np.float32).reshape(4, 3)
    base = Tensor(data.copy())
    values = base.transpose(0, 1)
    reference_base = torch.from_numpy(data.copy())
    reference_values = reference_base.transpose(0, 1)
    indices = np.array([[2, 0, 2]], np.int64)
    sparse = ms.sparse_coo_tensor(Tensor(indices), values, (3, 4))
    reference = torch.sparse_coo_tensor(torch.from_numpy(indices), reference_values, (3, 4))
    assert_tensor(sparse.to_dense(), reference.to_dense())
    base.add_(1)
    reference_base.add_(1)
    assert_tensor(sparse.to_dense(), reference.to_dense())
    assert_tensor(sparse.coalesce(), reference.coalesce())
