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
"""Unified sparse Tensor backward and mutation contracts."""
# pylint: disable=protected-access
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import Tensor, mint
from tests.st.pynative.test_unified_sparse_tensor import assert_tensor, inputs, mark, pair


@pytest.fixture(autouse=True, scope='module')
def cpu_pynative():
    """Use the supported sparse backend for all backward tests."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device('CPU')


@mark
@pytest.mark.parametrize('hybrid', [False, True])
@pytest.mark.parametrize('mode', ['dense', 'values', 'neg', 'add', 'transpose'])
def test_constructor_gradient_original_entry_order(hybrid, mode):
    """
    Feature: first-order autograd.
    Description: Exercise first-order autograd through the public Tensor API.
    Expectation: each duplicate entry receives the logical gradient once.
    """
    indices, values, size = inputs(hybrid)
    index = Tensor(indices)

    def forward(value):
        sparse = ms.sparse_coo_tensor(index, value, size)
        if mode == 'values':
            return sparse.coalesce().values().sum()
        if mode == 'neg':
            return sparse.neg().to_dense().sum()
        if mode == 'add':
            return mint.add(sparse, sparse).to_dense().sum()
        if mode == 'transpose':
            return sparse.transpose(0, 1).to_dense().sum()
        return sparse.to_dense().sum()

    reference_values = torch.tensor(values, requires_grad=True)
    reference = torch.sparse_coo_tensor(torch.from_numpy(indices), reference_values, size, check_invariants=True)
    if mode == 'values':
        loss = reference.coalesce().values().sum()
    elif mode == 'neg':
        loss = reference.neg().to_dense().sum()
    elif mode == 'add':
        loss = (reference + reference).to_dense().sum()
    elif mode == 'transpose':
        loss = reference.transpose(0, 1).to_dense().sum()
    else:
        loss = reference.to_dense().sum()
    loss.backward()
    actual = ms.grad(forward)(Tensor(values))
    assert_tensor(actual, reference_values.grad)

@mark
@pytest.mark.parametrize('hybrid', [False, True])
def test_sparse_mask_dense_gradient(hybrid):
    """
    Feature: mask derivative.
    Description: Exercise mask derivative through the public Tensor API.
    Expectation: dense self gradient and repeated-coordinate accumulation.
    """
    mask, reference_mask = pair(hybrid)
    data = np.ones(mask.shape, np.float32)
    actual = ms.grad(lambda x: x.sparse_mask(mask).to_dense().sum())(Tensor(data))
    reference = torch.tensor(data, requires_grad=True)
    reference.sparse_mask(reference_mask).to_dense().sum().backward()
    assert_tensor(actual, reference.grad)

@mark
def test_dense_regression():
    """
    Feature: dense fast path.
    Description: Exercise dense fast path through the public Tensor API.
    Expectation: unchanged ordinary arithmetic and gradient.
    """
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    x = Tensor(data)
    assert x.layout == ms.strided and not x.is_sparse and not x.is_sparse_csr
    np.testing.assert_array_equal(mint.add(x, x).asnumpy(), data * 2)
    np.testing.assert_array_equal(ms.grad(lambda a: mint.neg(a).sum())(x).asnumpy(), -np.ones_like(data))

@mark
@pytest.mark.parametrize('layout', ['coo', 'csr'])
def test_sparse_leaf_gradient_accumulation(layout):
    """
    Feature: sparse leaves.
    Description: Exercise sparse leaves through the public Tensor API.
    Expectation: repeated branches accumulate in the proper layout.
    """
    dense = np.array([[0, 2, 0], [3, 0, 4]], np.float32)
    value = Tensor(dense).to_sparse() if layout == 'coo' else Tensor(dense).to_sparse_csr()
    reference = torch.tensor(dense).to_sparse() if layout == 'coo' else torch.tensor(dense).to_sparse_csr()
    reference.requires_grad_()
    result = ms.grad(lambda x: (x.to_dense() + x.to_dense()).sum())(value)
    if layout == 'csr':
        # ARM lacks MKL's CSR accumulation; the equivalent derivative preserves CSR.
        (reference.to_dense() * 2).sum().backward()
    else:
        # COO accumulation is supported: compare the same graph and coalesced state.
        (reference.to_dense() + reference.to_dense()).sum().backward()
    assert_tensor(result, reference.grad)

@mark
@pytest.mark.parametrize('reverse', [False, True])
def test_mixed_layout_gradient_accumulation(reverse):
    """
    Feature: sparse/dense gradient sums.
    Description: Exercise sparse/dense gradient sums through the public Tensor API.
    Expectation: both arrival orders preserve logical gradients.
    """
    sparse, reference = pair()
    sparse = sparse.coalesce()
    reference = reference.coalesce().requires_grad_()

    def forward(x):
        a, b = x.to_dense(masked_grad=True), x.to_dense(masked_grad=False)
        return (b + a if reverse else a + b).sum()

    result = ms.grad(forward)(sparse)
    a, b = reference.to_dense(masked_grad=True), reference.to_dense(masked_grad=False)
    (b + a if reverse else a + b).sum().backward()
    assert_tensor(result, reference.grad)

@mark
def test_illegal_inplace_is_rejected_before_writing():
    """
    Feature: mutation validation.
    Description: Exercise mutation validation through the public Tensor API.
    Expectation: illegal leaf updates leave data and version intact.
    """
    sparse, _ = pair()
    dense = Tensor(np.ones((2, 3), np.float32))
    before = dense.asnumpy().copy()
    version = dense._version
    with pytest.raises(RuntimeError, match='leaf|inplace'):
        ms.grad(lambda x: x.add_(sparse).sum())(dense)
    np.testing.assert_array_equal(dense.asnumpy(), before)
    assert dense._version == version

@mark
def test_detached_values_and_saved_component_version():
    """
    Feature: raw values and saved aliases.
    Description: Exercise raw values and saved aliases through the public Tensor API.
    Expectation: detached access and version mismatch detection.
    """
    indices, values, size = inputs(False)
    index = Tensor(indices)
    detached_grad = ms.grad(lambda v: ms.sparse_coo_tensor(index, v, size)._values().sum())(Tensor(values))
    np.testing.assert_array_equal(detached_grad.asnumpy(), np.zeros_like(values))

    def forward(value):
        sparse = ms.sparse_coo_tensor(index, value, size).coalesce()
        output = sparse.to_dense().sum()
        sparse._values().copy_(Tensor(np.ones((2,), np.float32)))
        return output

    with pytest.raises(RuntimeError, match='version|modified|inplace'):
        ms.grad(forward)(Tensor(values))

@mark
@pytest.mark.parametrize('leaf,derived_view', [(True, False), (False, False), (False, True)])
def test_differentiable_component_update_rejected(leaf, derived_view):
    """
    Feature: unsupported view rebase.
    Description: Exercise unsupported view rebase through the public Tensor API.
    Expectation: explicit rejection before modifying shared values.
    """
    from mindspore.ops.auto_generate import inplace_muls
    indices = Tensor(np.array([[0, 1], [1, 0]], np.int64))
    values = Tensor(np.array([2, 3], np.float32))
    sparse = ms.sparse_coo_tensor(indices, values, (2, 2), is_coalesced=True)
    original = sparse.to_dense().asnumpy().copy()
    observed = {}

    def forward(x):
        parent = x if leaf else x.neg()
        view = parent.values()
        if derived_view:
            view = view.reshape((1, 2))
        observed.update(parent=parent, view=view, data=view.asnumpy().copy(),
                        parent_version=parent._version, view_version=view._version)
        inplace_muls(view, 2)
        return parent.to_dense().sum()

    with pytest.raises(RuntimeError, match='leaf|inplace|unsupported'):
        ms.grad(forward)(sparse)
    np.testing.assert_array_equal(sparse.to_dense().asnumpy(), original)
    np.testing.assert_array_equal(observed['view'].asnumpy(), observed['data'])
    np.testing.assert_array_equal(observed['parent'].to_dense().asnumpy(), original if leaf else -original)
    assert observed['parent']._version == observed['parent_version']
    assert observed['view']._version == observed['view_version']

@mark
def test_large_logical_sparse_zero_gradient():
    """
    Feature: sparse zero gradients.
    Description: Exercise sparse zero gradients through the public Tensor API.
    Expectation: allocation depends on nnz, not logical element count.
    """
    sparse = ms.sparse_coo_tensor(Tensor(np.array([[99999999], [99999999]], np.int64)),
                                  Tensor(np.array([1], np.float32)), (100000000, 100000000),
                                  is_coalesced=True)
    # The disconnected sparse input must receive a sparse empty zero gradient.
    result = ms.grad(lambda x: Tensor(2., ms.float32))(sparse)
    assert result.is_sparse and result._nnz() == 0 and result.shape == sparse.shape
    # Exercise InplaceZero's own Bprop rule in addition to the disconnected-input path.
    result = ms.grad(lambda x: x.neg().zero_().values().sum())(sparse)
    assert result.is_sparse and result._nnz() == 0 and result.shape == sparse.shape
    with pytest.raises(RuntimeError, match='explicit.*sensitivity|implicit.*seed'):
        ms.grad(lambda x: x.neg())(sparse)

@mark
def test_copy_shape_change_requires_no_grad():
    """
    Feature: structural copy and gradient metadata.
    Description: Copy a different COO shape with and without an active gradient path.
    Expectation: No-grad copy resizes; differentiable shape changes fail before writing.
    """
    source = ms.sparse_coo_tensor([[0, 1], [1, 2]], [4., 5.], (3, 3), is_coalesced=True)
    destination, _ = pair()
    assert destination.copy_(source) is destination
    assert destination.shape == (3, 3)
    np.testing.assert_array_equal(destination.to_dense().asnumpy(), source.to_dense().asnumpy())
    original, _ = pair()
    observed = {}

    def forward(x):
        parent = x.neg()
        observed.update(parent=parent, before=parent.to_dense().asnumpy().copy(),
                        version=parent._version)
        return parent.copy_(source).to_dense().sum()

    with pytest.raises(RuntimeError, match='shape change.*unsupported'):
        ms.grad(forward)(original)
    assert observed['parent'].shape == original.shape
    np.testing.assert_array_equal(observed['parent'].to_dense().asnumpy(), observed['before'])
    assert observed['parent']._version == observed['version']

@mark
@pytest.mark.parametrize('layout', ['coo', 'csr'])
def test_layout_conversion_clone_cast_gradient(layout):
    """
    Feature: differentiable layout and dtype conversions.
    Description: Convert dense to sparse, clone, cast and return to dense in a scalar loss.
    Expectation: First-order dense input gradient matches fixed PyTorch.
    """
    data = np.array([[0., 2., 0.], [3., 0., 4.]], np.float32)

    def forward(x):
        sparse = x.to_sparse() if layout == 'coo' else x.to_sparse_csr()
        return sparse.clone().to(ms.float64).to_dense().sum()

    expected = torch.tensor(data, requires_grad=True)
    sparse = expected.to_sparse() if layout == 'coo' else expected.to_sparse_csr()
    sparse.clone().to(torch.float64).to_dense().sum().backward()
    assert_tensor(ms.grad(forward)(Tensor(data)), expected.grad)

@mark
@pytest.mark.parametrize('index_dtype', [np.int32, np.int64])
def test_csr_constructor_gradient(index_dtype):
    """
    Feature: differentiable CSR construction.
    Description: Differentiate a values-based loss through the CSR constructor.
    Expectation: Original values gradients match the fixed PyTorch reference.
    """
    crow, col = np.array([0, 1, 3], index_dtype), np.array([1, 0, 2], index_dtype)
    values = np.array([2, 3, 4], np.float32)
    actual = ms.grad(lambda v: ms.sparse_csr_tensor(Tensor(crow), Tensor(col), v, (2, 3)).values().sum())(Tensor(values))
    reference = torch.tensor(values, requires_grad=True)
    torch.sparse_csr_tensor(torch.from_numpy(crow), torch.from_numpy(col), reference, (2, 3)).values().sum().backward()
    assert_tensor(actual, reference.grad)
