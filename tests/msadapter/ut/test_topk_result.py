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
"""Topk return contracts without executing backend tensor operators."""

import pickle
from unittest.mock import patch

import pytest
from mindspore import msadapter as msa
from mindspore.msadapter import _tensor
from mindspore.msadapter.ops import comparison
import torch  # pylint: disable=wrong-import-order  # Activate the Adapter proxy first.


@pytest.mark.parametrize("entry_name", ["adapter", "proxy", "tensor", "stub"])
@pytest.mark.parametrize("pyboost,available", [(True, True), (False, True), (True, False)])
def test_topk_named_fields_and_arguments(entry_name, pyboost, available):
    """
    Feature: Topk named output compatibility.
    Description: Call each public entry with mocked mint and fallback backends.
    Expectation: Arguments and output identities are preserved, with fields and tuple unpacking.
    """
    owner = {"adapter": msa, "proxy": torch, "tensor": msa.Tensor, "stub": _tensor.StubTensor}[entry_name]
    entry = owner.topk
    source, values, indices = object(), object(), object()
    with patch.object(comparison, "use_pyboost", return_value=pyboost), \
            patch.object(comparison, "has_topk", available), \
            patch.object(comparison.mindspore.mint, "topk", return_value=(values, indices),
                         create=True) as mint_topk, \
            patch.object(comparison.ops, "topk", return_value=(values, indices)) as fallback:
        result = entry(source, 2, dim=0, largest=False, sorted=False)
        selected, unused = (mint_topk, fallback) if pyboost and available else (fallback, mint_topk)
        selected.assert_called_once_with(source, 2, 0, False, False)
        unused.assert_not_called()
        assert isinstance(result, tuple)
        assert len(result) == 2
        actual_values, actual_indices = result
        assert result.values is actual_values is values
        assert result.indices is actual_indices is indices
        with pytest.raises(AttributeError):
            result.values = object()
        selected.reset_mock()
        entry(source, 1)
        selected.assert_called_once_with(source, 1, -1, True, True)


def test_topk_result_reconstruction():
    """
    Feature: Topk result reconstruction.
    Description: Rebuild outputs through the existing subclass converter and pickle.
    Expectation: Tuple contents and named fields survive without changing the converter.
    """
    with patch.object(comparison, "use_pyboost", return_value=False), \
            patch.object(comparison.ops, "topk", return_value=(7, 2)):
        result = msa.topk(object(), 1)
    # The default Tensor subclass hook reconstructs tuple outputs from an iterable.
    converted = _tensor._convert_torch_function_result(result, msa.Tensor)  # pylint: disable=protected-access
    for rebuilt in (converted, pickle.loads(pickle.dumps(result))):
        assert type(rebuilt) is type(result)
        assert rebuilt.values == 7
        assert rebuilt.indices == 2


def test_topk_backend_error_propagates():
    """
    Feature: Topk backend errors.
    Description: Inject a backend error for an invalid selection.
    Expectation: The original error is propagated without fabricating a named result.
    """
    failure = ValueError("invalid k")
    with patch.object(comparison, "use_pyboost", return_value=False), \
            patch.object(comparison.ops, "topk", side_effect=failure), \
            pytest.raises(ValueError) as caught:
        msa.topk(object(), -1)
    assert caught.value is failure
