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
"""Contract tests for PyTorch-compatible floor division APIs."""

# Import order intentionally installs the MSAdapter Torch proxy first.
# pylint: disable=wrong-import-order

import pytest

from mindspore import msadapter as msa
from torch import floor_divide as torch_floor_divide


def test_floor_divide_exports_and_entrypoints():
    """
    Feature: Floor division API entrypoints.
    Description: Call Torch, ops, Tensor, operator and scalar-first forms on integer tensors.
    Expectation: All entrypoints agree with floor-division semantics and dtypes.
    """
    assert torch_floor_divide is msa.floor_divide is msa.ops.floor_divide
    tensor = msa.tensor([7, -7, 8, -8], dtype=msa.int64)
    expected = [1, -2, 2, -2]
    assert torch_floor_divide(tensor, 4).tolist() == expected
    assert msa.floor_divide(tensor, 4).tolist() == expected
    assert msa.ops.floor_divide(tensor, 4).tolist() == expected
    assert tensor.floor_divide(4).tolist() == expected
    assert (tensor // 4).tolist() == expected
    assert (4 // msa.tensor([7, -7, 8, -8], dtype=msa.int64)).tolist() == [0, -1, 0, -1]
    assert torch_floor_divide(4, msa.tensor([2, 3, 4], dtype=msa.int64)).tolist() == [2, 1, 1]
    assert (tensor // -2).tolist() == [-4, 3, -4, 4]
    assert msa.tensor([-7, -7, 7, 7], dtype=msa.int64).__floordiv__(2).tolist() == [-4, -4, 3, 3]


def test_floor_divide_dtype_broadcast_and_special_values():
    """
    Feature: Promotion, broadcasting and numeric edge values.
    Description: Exercise int/float dtypes, broadcasting, scalar values and special floats.
    Expectation: Dtype promotion and values follow PyTorch floor division.
    """
    for dtype in (msa.int32, msa.int64, msa.float16, msa.float32, msa.float64):
        tensor = msa.tensor([7, -7], dtype=dtype)
        result = torch_floor_divide(tensor, 2)
        assert result.dtype == dtype
        assert result.tolist() == [3, -4]
    mixed = torch_floor_divide(msa.tensor([7, -7], dtype=msa.int32),
                               msa.tensor([2, 2], dtype=msa.int64))
    assert mixed.dtype == msa.int64
    assert mixed.tolist() == [3, -4]
    assert torch_floor_divide(msa.tensor([7, -7], dtype=msa.int32), 2).dtype == msa.int32

    broadcast = torch_floor_divide(
        msa.tensor([[7], [8]], dtype=msa.int64),
        msa.tensor([1, 2, 3], dtype=msa.int64))
    assert broadcast.tolist() == [[7, 3, 2], [8, 4, 2]]
    assert msa.tensor(7, dtype=msa.int64).__floordiv__(4).item() == 1
    assert (msa.tensor(-7.0) // 2.0).item() == -4.0
    assert (msa.tensor(7.5) // 2.0).item() == 3.0
    special = torch_floor_divide(msa.tensor([float("inf"), float("-inf"), float("nan")]), 2.0)
    assert special[0].isnan().item()
    assert special[1].isnan().item()
    assert special[2].isnan().item()


def test_floor_divide_out_argument():
    """
    Feature: ``out=`` handling for floor division.
    Description: Write into matching/mismatched outputs, check identity, cast validation and aliasing.
    Expectation: Output values, identity, resizing and cast errors match PyTorch.
    """
    tensor = msa.tensor([7, -7], dtype=msa.int64)
    out = msa.tensor([0, 0], dtype=msa.int64)
    result = torch_floor_divide(tensor, 4, out=out)
    assert result is out
    assert out.tolist() == [1, -2]

    float_out = msa.tensor([0.0, 0.0], dtype=msa.float32)
    assert torch_floor_divide(tensor, 4, out=float_out) is float_out
    assert float_out.tolist() == [1.0, -2.0]
    bad_out = msa.tensor([0, 0], dtype=msa.int32)
    with pytest.raises(RuntimeError, match="can't be cast"):
        torch_floor_divide(msa.tensor([7.5, -7.5]), 2.0, out=bad_out)

    resized = msa.tensor([0, 0, 0], dtype=msa.int64)
    with pytest.warns(UserWarning, match="was resized"):
        assert torch_floor_divide(tensor, 4, out=resized) is resized
    assert resized.shape == (2,)
    assert resized.tolist() == [1, -2]

    alias = msa.tensor([7, -7], dtype=msa.int64)
    assert torch_floor_divide(alias, 4, out=alias) is alias
    assert alias.tolist() == [1, -2]
    with pytest.raises(TypeError, match="argument 'out' must be Tensor"):
        torch_floor_divide(tensor, 4, out=[0, 0])
    with msa.enable_grad():
        grad_out = msa.tensor([0, 0], dtype=msa.int64, requires_grad=True)
        with pytest.raises(RuntimeError, match="don't support automatic differentiation"):
            torch_floor_divide(tensor, 4, out=grad_out)


def test_floor_divide_inplace_semantics_and_errors():
    """
    Feature: In-place floor division rules.
    Description: Use ``//=`` and ``floor_divide_``, cast checks, broadcasting and leaf grad errors.
    Expectation: Identity is preserved, values update, and invalid casts/broadcast/grad raise.
    """
    tensor = msa.tensor([7, -7], dtype=msa.int64)
    result = tensor.__ifloordiv__(4)
    assert result is tensor
    assert tensor.tolist() == [1, -2]
    second = msa.tensor([7, -7], dtype=msa.int64)
    assert second.floor_divide_(4) is second
    assert second.tolist() == [1, -2]

    int_tensor = msa.tensor([7, -8], dtype=msa.int32)
    with pytest.raises(RuntimeError):
        int_tensor //= 2.0
    assert int_tensor.tolist() == [7, -8]

    broadcast = msa.tensor([[7], [8]], dtype=msa.int64)
    with pytest.raises(RuntimeError, match="doesn't match the broadcast shape"):
        broadcast //= msa.tensor([1, 2, 3], dtype=msa.int64)

    with msa.enable_grad():
        leaf = msa.tensor([4.0], requires_grad=True)
        with pytest.raises(RuntimeError, match="leaf Variable"):
            leaf //= 2
        with pytest.raises(RuntimeError, match="leaf Variable"):
            leaf //= msa.tensor([1.0, 2.0])
        view = msa.tensor([4.0, 5.0], requires_grad=True).narrow(0, 0, 1)
        with pytest.raises(RuntimeError, match="view of a leaf Variable"):
            view //= 2


def test_floor_divide_unsupported_dtypes_and_zero_division():
    """
    Feature: Unsupported dtype and integer zero-division errors.
    Description: Divide bool/complex values and integer tensors by zero.
    Expectation: PyTorch-compatible NotImplementedError and ZeroDivisionError are raised.
    """
    with pytest.raises(NotImplementedError, match="not implemented for 'Bool'"):
        torch_floor_divide(msa.tensor([True, False]), msa.tensor([True, True]))
    with pytest.raises(NotImplementedError, match="ComplexFloat"):
        torch_floor_divide(msa.tensor([1.0 + 1.0j], dtype=msa.complex64), 2)
    with pytest.raises(NotImplementedError, match="ComplexDouble"):
        torch_floor_divide(msa.tensor([1.0 + 1.0j], dtype=msa.complex128), 2)
    with pytest.raises(NotImplementedError, match="ComplexFloat"):
        torch_floor_divide(msa.tensor([7]), 2.0 + 1.0j)
    with pytest.raises(RuntimeError, match="ZeroDivisionError"):
        torch_floor_divide(msa.tensor([5, 6]), 0)
    with pytest.raises(RuntimeError, match="ZeroDivisionError"):
        torch_floor_divide(msa.tensor([5, 6]), msa.tensor([2, 0]))
    with pytest.raises(RuntimeError, match="ZeroDivisionError"):
        torch_floor_divide(5, msa.tensor([0]))
    assert torch_floor_divide(msa.tensor([5.0]), 0.0).tolist() == [float("inf")]
    assert torch_floor_divide(msa.tensor([True]), 2).tolist() == [0]


def test_floor_divide_meta_scalar_first():
    """
    Feature: Meta-device floor division with scalar-first operand.
    Description: Compute scalar // meta tensor without allocating on Ascend.
    Expectation: Result stays on meta device with expected shape/dtype.
    """
    meta = msa.tensor([2, 3], dtype=msa.int64, device="meta")
    result = torch_floor_divide(4, meta)
    assert str(result.device) == "meta"
    assert tuple(result.shape) == (2,)


def test_floor_divide_signature_errors():
    """
    Feature: Signature validation matching PyTorch.
    Description: Call floor_divide with positional out or out keyword on Tensor method.
    Expectation: Python rejects unsupported signatures with TypeError.
    """
    tensor = msa.tensor([7, -7], dtype=msa.int64)
    out = msa.tensor([0, 0], dtype=msa.int64)
    with pytest.raises(TypeError):
        torch_floor_divide(tensor, 4, out)
    with pytest.raises(TypeError):
        tensor.floor_divide(4, out=out)
