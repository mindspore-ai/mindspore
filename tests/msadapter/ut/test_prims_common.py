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
"""Tests for PyTorch-compatible primitive shape helpers."""

import pytest

from mindspore import msadapter
from msadapter._prims_common import make_contiguous_strides_for


@pytest.mark.parametrize(
    "shape,row_major,expected",
    [
        ((), True, ()),
        ((7,), True, (1,)),
        ((0,), True, (1,)),
        ((2, 3), True, (3, 1)),
        ((0, 3), True, (3, 1)),
        ((2, 0, 4), True, (4, 4, 1)),
        ((2, 3, 4), True, (12, 4, 1)),
        ((2, 3, 4), False, (12, 1, 3)),
        ((2, 0, 4), False, (4, 1, 1)),
        ((2, 3, 4, 5), False, (60, 20, 1, 4)),
        ((2, 3), False, (1, 2)),
        ((2, 3), 0, (1, 2)),
    ],
)
def test_make_contiguous_strides_for(shape, row_major, expected):
    """Cover scalar, empty, zero-size, batched and both matrix layouts."""
    assert make_contiguous_strides_for(shape, row_major=row_major) == expected


@pytest.mark.parametrize("shape", [None, 3, "2,3", [2, object()]])
def test_make_contiguous_strides_for_rejects_invalid_shapes(shape):
    """Reject non-sequences and values that cannot be compared as dimensions."""
    with pytest.raises((AssertionError, TypeError)):
        make_contiguous_strides_for(shape)


@pytest.mark.parametrize("shape", [(-1,), (2, -3)])
def test_make_contiguous_strides_for_rejects_negative_integer_dimensions(shape):
    """Match the Adapter's public size check for negative integer dimensions."""
    with pytest.raises(RuntimeError, match="Expected .* to be >= 0"):
        make_contiguous_strides_for(shape)


def test_make_contiguous_strides_for_accepts_sequence_shapes():
    """Accept shape sequences beyond tuples and lists, as PyTorch does."""
    assert make_contiguous_strides_for(range(3)) == (2, 2, 1)


def test_make_contiguous_strides_for_accepts_torch_size():
    """Support the Adapter's torch.Size-compatible shape type."""
    assert make_contiguous_strides_for(msadapter.Size([2, 3])) == (3, 1)


def test_make_contiguous_strides_for_uses_symbolic_max(monkeypatch):
    """Preserve symbolic dimensions through the Adapter symbolic max helper."""

    class FakeSymInt(msadapter.SymInt):
        """Symbolic dimension stand-in for the helper's public contract."""

    symbolic_dimension = FakeSymInt()
    calls = []

    def fake_sym_max(value, minimum):
        calls.append((value, minimum))
        return 5

    monkeypatch.setattr(msadapter, "sym_max", fake_sym_max, raising=False)
    assert make_contiguous_strides_for((2, symbolic_dimension, 3)) == (15, 3, 1)
    assert calls == [(symbolic_dimension, 1)]


def test_make_contiguous_strides_for_reports_unsupported_symbolic_max(monkeypatch):
    """Fail explicitly when symbolic shape arithmetic is unavailable."""

    class FakeSymInt(msadapter.SymInt):
        """Symbolic dimension stand-in for unsupported-runtime coverage."""

    monkeypatch.delattr(msadapter, "sym_max", raising=False)
    with pytest.raises(NotImplementedError, match="msadapter.sym_max"):
        make_contiguous_strides_for((FakeSymInt(),))
