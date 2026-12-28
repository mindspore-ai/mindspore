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
"""Contract tests for PyTorch-compatible ``index_copy`` and ``index_copy_``."""

# Import order intentionally installs the MSAdapter Torch proxy first.
# pylint: disable=wrong-import-order

import pytest

from mindspore import msadapter as msa
from torch import index_copy as torch_index_copy


def test_index_copy_exports_and_out_of_place_semantics():
    """
    Feature: Public index_copy names and out-of-place behavior.
    Description: Copy rows and columns with dim and negative dim through Torch and Tensor APIs.
    Expectation: Input is unchanged, result is a fresh tensor with PyTorch values.
    """
    assert torch_index_copy is msa.index_copy
    assert hasattr(msa.Tensor, "index_copy")
    assert hasattr(msa.Tensor, "index_copy_")
    tensor = msa.tensor([[1, 2], [3, 4], [5, 6]])
    index = msa.tensor([0, 2])
    source = msa.tensor([[7, 8], [9, 10]])
    result = torch_index_copy(tensor, 0, index, source)
    assert result.tolist() == [[7, 8], [3, 4], [9, 10]]
    assert tensor.tolist() == [[1, 2], [3, 4], [5, 6]]
    assert result is not tensor
    assert result.data_ptr() != tensor.data_ptr()
    assert tensor.index_copy(0, index, source).tolist() == [[7, 8], [3, 4], [9, 10]]
    assert tensor.index_copy(-1, msa.tensor([1, 0]), msa.tensor([[7, 0], [8, 0], [9, 0]])).tolist() == [
        [0, 7], [0, 8], [0, 9]]


def test_index_copy_inplace_identity_and_mutation():
    """
    Feature: In-place index_copy_ semantics.
    Description: Mutate a tensor through Tensor.index_copy_ and check object identity.
    Expectation: The same Python object is returned and storage is updated in place.
    """
    tensor = msa.tensor([[1, 2], [3, 4], [5, 6]])
    returned = tensor.index_copy_(0, msa.tensor([1, 0]), msa.tensor([[20, 21], [10, 11]]))
    assert returned is tensor
    assert tensor.tolist() == [[10, 11], [20, 21], [5, 6]]


def test_index_copy_scalar_and_empty_cases():
    """
    Feature: Scalar destinations/sources and empty index behavior.
    Description: Copy scalars, 0-D indices, empty index and empty slice dimensions.
    Expectation: PyTorch scalar/empty semantics and fresh-copy/identity rules are preserved.
    """
    scalar_result = torch_index_copy(
        msa.tensor(1), 0, msa.tensor([0]), msa.tensor(5))
    assert scalar_result.shape == ()
    assert scalar_result.item() == 5
    scalar = msa.tensor(1)
    assert scalar.index_copy_(0, msa.tensor([0]), msa.tensor(5)) is scalar
    assert scalar.item() == 5

    tensor = msa.tensor([1, 2, 3])
    assert tensor.index_copy(0, msa.tensor([1]), msa.tensor(9)).tolist() == [1, 9, 3]
    assert tensor.index_copy(0, msa.tensor(1), msa.tensor(8)).tolist() == [1, 8, 3]

    empty_index = msa.tensor([], dtype=msa.int64)
    empty_source = msa.tensor([], dtype=msa.int64)
    copied = tensor.index_copy(0, empty_index, empty_source)
    assert copied is not tensor
    assert copied.tolist() == tensor.tolist()
    assert tensor.index_copy_(0, empty_index, empty_source) is tensor

    empty_slice = msa.tensor([[]], dtype=msa.int64)
    zero_dim_input = msa.tensor([[], []], dtype=msa.int64)
    result = zero_dim_input.index_copy(
        0, msa.tensor([5], dtype=msa.int64), empty_slice)
    assert result.shape == (2, 0)
    assert result is not zero_dim_input
    assert zero_dim_input.index_copy_(
        0, msa.tensor([5], dtype=msa.int64), empty_slice) is zero_dim_input


def test_index_copy_out_argument():
    """
    Feature: ``out=`` support for ``torch.index_copy``.
    Description: Write into matching, resized and non-contiguous outputs and reject wrong dtype.
    Expectation: Output identity/dtype/resize semantics match PyTorch.
    """
    tensor = msa.tensor([[1, 2], [3, 4]])
    index = msa.tensor([0])
    source = msa.tensor([[7, 8]])
    out = msa.tensor([[0, 0], [0, 0]], dtype=msa.int64)
    returned = torch_index_copy(tensor, 0, index, source, out=out)
    assert returned is out
    assert out.tolist() == [[7, 8], [3, 4]]

    resized = msa.tensor([0, 0, 0], dtype=msa.int64)
    with pytest.warns(UserWarning, match="was resized"):
        assert torch_index_copy(tensor, 0, index, source, out=resized) is resized
    assert resized.shape == (2, 2)
    assert resized.tolist() == [[7, 8], [3, 4]]

    noncontiguous = msa.tensor([[0, 0], [0, 0]], dtype=msa.int64).t()
    assert torch_index_copy(tensor, 0, index, source, out=noncontiguous) is noncontiguous
    assert noncontiguous.tolist() == [[7, 8], [3, 4]]

    with pytest.raises(RuntimeError, match="Expected out tensor to have dtype"):
        torch_index_copy(tensor, 0, index, source, out=msa.tensor([[0.0, 0.0], [0.0, 0.0]]))


def test_index_copy_meta_autograd_and_noncontiguous():
    """
    Feature: Meta, autograd and non-contiguous index_copy coverage.
    Description: Run meta dispatch, gradient propagation, and transposed input/source.
    Expectation: Meta metadata, gradients and non-contiguous values match PyTorch.
    """
    meta_input = msa.tensor([[1, 2], [3, 4]], device="meta")
    meta_index = msa.tensor([0], device="meta")
    meta_source = msa.tensor([[7, 8]], device="meta")
    meta_result = torch_index_copy(meta_input, 0, meta_index, meta_source)
    assert str(meta_result.device) == "meta"
    assert tuple(meta_result.shape) == (2, 2)

    base = msa.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    source = msa.tensor([[5.0, 6.0]], requires_grad=True)
    index = msa.tensor([0], dtype=msa.int64)
    output = torch_index_copy(base, 0, index, source)
    output.sum().backward()
    assert base.grad.tolist() == [[0.0, 0.0], [1.0, 1.0]]
    assert source.grad.tolist() == [[1.0, 1.0]]

    transposed = msa.tensor([[1, 2], [3, 4]], dtype=msa.int64).t()
    noncontiguous_source = msa.tensor([[5, 6]], dtype=msa.int64)
    result = torch_index_copy(transposed, 0, msa.tensor([0]), noncontiguous_source)
    assert result.tolist() == [[5, 6], [2, 4]]


def test_index_copy_inplace_autograd_overlap_and_alias_errors():
    """
    Feature: In-place index_copy autograd/overlap validation.
    Description: Write into leaf/view-of-leaf tensors, expanded tensors, and aliasing source.
    Expectation: PyTorch-compatible RuntimeError messages are raised before mutation.
    """
    with msa.enable_grad():
        leaf = msa.tensor([[1.0, 2.0]], requires_grad=True)
        with pytest.raises(RuntimeError, match="leaf Variable"):
            leaf.index_copy_(0, msa.tensor([0]), msa.tensor([[3.0, 4.0]]))
        view = msa.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True).narrow(0, 0, 1)
        with pytest.raises(RuntimeError, match="view of a leaf Variable"):
            view.index_copy_(0, msa.tensor([0]), msa.tensor([[3.0, 4.0]]))

    tensor = msa.tensor([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(RuntimeError, match="single memory location"):
        tensor.index_copy_(0, msa.tensor([0, 1]), tensor)
    with pytest.raises(RuntimeError, match="single memory location"):
        tensor.index_copy_(0, msa.tensor([0]), tensor[1:])

    expanded = msa.tensor([[1.0, 2.0]]).expand(2, 2)
    with pytest.raises(RuntimeError, match="more than one element"):
        expanded.index_copy_(0, msa.tensor([0]), msa.tensor([[3.0, 4.0]]))


def test_index_copy_bounds_scalar_and_meta():
    """
    Feature: Bounds validation for scalar inputs and meta dispatch.
    Description: Use an out-of-range scalar index and a meta-device scalar input.
    Expectation: Non-meta scalar bounds raise IndexError; meta scalar copy keeps shape.
    """
    with pytest.raises(IndexError, match="out of bounds"):
        torch_index_copy(msa.tensor(1.0), 0, msa.tensor([5]), msa.tensor(3.0))
    meta_scalar = msa.tensor(1.0, device="meta")
    result = torch_index_copy(meta_scalar, 0, msa.tensor([0], device="meta"),
                              msa.tensor(3.0, device="meta"))
    assert str(result.device) == "meta"
    assert result.shape == ()


def test_index_copy_validation_errors():
    """
    Feature: Index_copy validation order and error classes.
    Description: Pass invalid dimensions, index shapes/dtypes, sources, devices and bounds.
    Expectation: PyTorch-compatible IndexError/RuntimeError/TypeError are raised.
    """
    tensor = msa.tensor([[1, 2], [3, 4]])
    index = msa.tensor([0])
    source = msa.tensor([[7, 8]])
    with pytest.raises(IndexError, match="Dimension out of range"):
        torch_index_copy(tensor, 2, index, source)
    with pytest.raises(TypeError, match="argument 'dim' must be int"):
        torch_index_copy(tensor, "0", index, source)
    with pytest.raises(IndexError, match="Index should have dimension 1 or 0"):
        torch_index_copy(tensor, 0, msa.tensor([[0]]), source)
    with pytest.raises(IndexError, match="When source is scalar"):
        torch_index_copy(tensor, 0, msa.tensor([0, 1]), msa.tensor(5))
    with pytest.raises(IndexError, match="dimensionality must match"):
        torch_index_copy(msa.tensor([1, 2]), 0, index, msa.tensor([[1]]))
    with pytest.raises(RuntimeError, match="Expected a long tensor"):
        torch_index_copy(tensor, 0, msa.tensor([0], dtype=msa.int32), source)
    with pytest.raises(RuntimeError, match="same dtype"):
        torch_index_copy(tensor, 0, index, msa.tensor([[7.0, 8.0]]))
    with pytest.raises(RuntimeError, match="same device"):
        torch_index_copy(tensor, 0, index, msa.tensor([[7, 8]], device="meta"))
    with pytest.raises(RuntimeError, match="same slice shapes"):
        torch_index_copy(tensor, 0, index, msa.tensor([[7, 8, 9]]))
    with pytest.raises(IndexError, match="Number of indices"):
        torch_index_copy(tensor, 0, msa.tensor([0, 1]), source)
    with pytest.raises(IndexError, match="out of bounds"):
        torch_index_copy(tensor, 0, msa.tensor([2]), source)
    with pytest.raises(IndexError, match="out of bounds"):
        torch_index_copy(tensor, 0, msa.tensor([-1]), source)
    with pytest.raises(TypeError):
        torch_index_copy([1, 2], 0, index, source)
    with pytest.raises(TypeError, match="argument 'out' must be Tensor"):
        torch_index_copy(tensor, 0, index, source, out=[1, 2])
    with msa.enable_grad():
        grad_out = msa.tensor([[0, 0], [0, 0]], dtype=msa.int64, requires_grad=True)
        with pytest.raises(RuntimeError, match="don't support automatic differentiation"):
            torch_index_copy(tensor, 0, index, source, out=grad_out)
    alias_source = msa.tensor([[5, 6], [7, 8]], dtype=msa.int64)
    alias_input = msa.tensor([[1, 2], [3, 4]], dtype=msa.int64)
    with pytest.raises(RuntimeError, match="single memory location"):
        torch_index_copy(alias_input, 0, msa.tensor([0, 1]), alias_source, out=alias_source)
    alias_out = msa.tensor([[1, 2], [3, 4]], dtype=msa.int64)
    assert torch_index_copy(alias_out, 0, msa.tensor([0]), msa.tensor([[5, 6]]),
                            out=alias_out) is alias_out
    assert alias_out.tolist() == [[5, 6], [3, 4]]
