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
"""Regression tests for Adapter's native version-counter protection."""

# These contracts intentionally exercise the private version-counter interface.
# pylint: disable=protected-access

import numpy as np
import pytest

from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize("as_tuple", [False, True])
def test_version_counter_restores_after_inplace_update(as_tuple):
    """
    Feature: Adapter autograd version protection.
    Description: Mutate a tensor inside a single-tensor or tuple context.
    Expectation: Versions increment inside and restore on exit without undoing data writes.
    """
    value = msa.arange(1, 3, dtype=msa.float32)
    other = msa.arange(3, 5, dtype=msa.float32)
    tensors = (value, other) if as_tuple else (value,)
    versions = tuple(tensor._version for tensor in tensors)
    argument = tensors if as_tuple else value
    with msa.autograd._unsafe_preserve_version_counter(argument):
        for tensor, version in zip(tensors, versions):
            tensor.add_(1.0)
            assert tensor._version > version
    assert tuple(tensor._version for tensor in tensors) == versions
    np.testing.assert_array_equal(value.asnumpy(), [2.0, 3.0])
    np.testing.assert_array_equal(other.asnumpy(), [4.0, 5.0] if as_tuple else [3.0, 4.0])


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.01)
def test_version_counter_nested_views_restore_on_exception():
    """
    Feature: Adapter autograd version protection.
    Description: Mutate an aliased view in nested contexts and raise in the outer context.
    Expectation: Each context restores its entry version and the original exception propagates.
    """
    value = msa.arange(1, 3, dtype=msa.float32)
    view = value.view(2)
    initial_version = value._version
    with pytest.raises(ValueError, match="outer failure"):
        with msa.autograd._unsafe_preserve_version_counter((value, view)):
            view.add_(1.0)
            outer_version = value._version
            assert outer_version > initial_version
            assert view._version == outer_version
            with msa.autograd._unsafe_preserve_version_counter(view):
                view.add_(1.0)
                assert value._version > outer_version
            assert value._version == view._version == outer_version
            raise ValueError("outer failure")
    assert value._version == view._version == initial_version
    np.testing.assert_array_equal(value.asnumpy(), [3.0, 4.0])


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize("protect", [False, True])
def test_version_counter_preserves_saved_tensor_checks(protect):
    """
    Feature: Adapter autograd saved-tensor version checks.
    Description: Change a saved tensor, restoring both data and version only in the protected case.
    Expectation: Unprotected modification fails backward; protected restoration yields the original gradient.
    """
    value = msa.arange(1, 3, dtype=msa.float32).requires_grad_(True)
    loss = (value * value).sum()
    if protect:
        with msa.no_grad(), msa.autograd._unsafe_preserve_version_counter(value):
            value.add_(1.0)
            value.sub_(1.0)
        loss.backward()
        np.testing.assert_array_equal(value.grad.asnumpy(), [2.0, 4.0])
    else:
        with msa.no_grad():
            value.add_(1.0)
        with pytest.raises(RuntimeError, match="[Vv]ersion|inplace|in-place"):
            loss.backward()
