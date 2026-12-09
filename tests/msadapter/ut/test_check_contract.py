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
"""Check the eager-only ``torch._check`` / ``torch._check_is_size`` entries."""

# These contract tests deliberately probe private torch/msadapter symbols.
# pylint: disable=protected-access

import pytest

from mindspore import msadapter as msa
from tests.mark_utils import arg_mark

CHECK_MARK = {"plat_marks": ["cpu_linux", "platform_ascend"], "level_mark": "level0",
              "card_mark": "onecard"}


@arg_mark(**CHECK_MARK)
def test_check_entries_imported_at_module_scope():
    """
    Feature: torch._check compatibility entry.
    Description: Import the two names exactly as HyperParallel EP collectives does at module scope.
    Expectation: The from-import succeeds and binds the adapter implementations.
    """
    from msadapter import _check, _check_is_size
    assert _check is msa._check
    assert _check_is_size is msa._check_is_size


@arg_mark(**CHECK_MARK)
def test_check_available_through_torch_proxy():
    """
    Feature: torch._check compatibility entry.
    Description: Read both names through the torch -> msadapter proxy frontend.
    Expectation: The proxy resolves the same function objects.
    """
    import torch
    assert torch.Tensor is msa.Tensor
    from torch import _check, _check_is_size
    assert _check is msa._check
    assert _check_is_size is msa._check_is_size


@arg_mark(**CHECK_MARK)
def test_check_accepts_true():
    """
    Feature: torch._check positive condition.
    Description: Call _check with a concrete true condition.
    Expectation: It returns None without raising.
    """
    assert msa._check(True) is None


@arg_mark(**CHECK_MARK)
@pytest.mark.parametrize("message, expected", [
    ("boom", "boom"),
    (lambda: "lazy boom", "lazy boom"),
])
def test_check_rejects_false(message, expected):
    """
    Feature: torch._check negative condition.
    Description: Call _check with a false condition and a str or callable message.
    Expectation: RuntimeError carries the supplied message.
    """
    with pytest.raises(RuntimeError, match=expected):
        msa._check(False, message)


@arg_mark(**CHECK_MARK)
def test_check_rejects_false_without_message():
    """
    Feature: torch._check negative condition.
    Description: Call _check with a false condition and no message.
    Expectation: RuntimeError carries a readable default message.
    """
    with pytest.raises(RuntimeError, match="Expected cond to be True"):
        msa._check(False)


@arg_mark(**CHECK_MARK)
@pytest.mark.parametrize("make_value", [lambda: 1, lambda: 0.5, lambda: msa.tensor(True)],
                         ids=["int", "float", "tensor"])
def test_check_rejects_non_bool(make_value):
    """
    Feature: torch._check concrete-only contract.
    Description: Pass an int, float or Tensor condition.
    Expectation: TypeError instead of a symbolic guard.
    """
    with pytest.raises(TypeError, match="Python bool"):
        msa._check(make_value())


@arg_mark(**CHECK_MARK)
@pytest.mark.parametrize("value", [0, 1, 4096])
def test_check_is_size_accepts_non_negative(value):
    """
    Feature: torch._check_is_size positive size.
    Description: Call _check_is_size with concrete non-negative Python ints.
    Expectation: It returns None without raising.
    """
    assert msa._check_is_size(value) is None


@arg_mark(**CHECK_MARK)
@pytest.mark.parametrize("value", [-1, -4096])
def test_check_is_size_rejects_negative(value):
    """
    Feature: torch._check_is_size negative size.
    Description: Call _check_is_size with a negative Python int and no message.
    Expectation: RuntimeError names the offending value, matching the upstream text.
    """
    with pytest.raises(RuntimeError, match=f"Expected {value} to be >= 0"):
        msa._check_is_size(value)


@arg_mark(**CHECK_MARK)
def test_check_is_size_rejects_negative_with_message():
    """
    Feature: torch._check_is_size negative size with a caller message.
    Description: Call _check_is_size with a negative int and a str or callable message.
    Expectation: The caller message replaces the default text.
    """
    with pytest.raises(RuntimeError, match="bad size"):
        msa._check_is_size(-1, "bad size")
    with pytest.raises(RuntimeError, match="lazy bad size"):
        msa._check_is_size(-1, lambda: "lazy bad size")


@arg_mark(**CHECK_MARK)
@pytest.mark.parametrize("make_value", [lambda: 1.5, lambda: "1", lambda: True, lambda: msa.tensor(1)],
                         ids=["float", "str", "bool", "tensor"])
def test_check_is_size_rejects_non_int(make_value):
    """
    Feature: torch._check_is_size concrete-only contract.
    Description: Pass a float, str, bool or Tensor size.
    Expectation: TypeError; symbolic sizes are not supported.
    """
    with pytest.raises(TypeError, match="Python int"):
        msa._check_is_size(make_value())
