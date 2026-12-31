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
"""Stack/context contract tests for ``torch.overrides.TorchFunctionMode``."""

# These tests intentionally inspect private mode-stack helpers.
# pylint: disable=protected-access,wrong-import-order

from contextvars import Context

import pytest

from msadapter import overrides as msa_overrides
from torch.overrides import (
    TorchFunctionMode,
    _get_current_function_mode,
    _get_current_function_mode_stack,
    _is_torch_function_mode_enabled,
    _len_torch_function_stack,
)


class _Mode(TorchFunctionMode):
    """Minimal mode placeholder for stack tests."""


def test_mode_stack_order_and_context_isolation():
    """
    Feature: Mode stack push/pop and context isolation.
    Description: Nest two modes and inspect the stack through Torch and MSAdapter paths.
    Expectation: Stack order is outermost-to-innermost and copied contexts have separate stacks.
    """
    outer, inner = _Mode(), _Mode()
    assert TorchFunctionMode is msa_overrides.TorchFunctionMode
    assert _get_current_function_mode_stack is msa_overrides._get_current_function_mode_stack
    assert _get_current_function_mode() is None
    assert _get_current_function_mode_stack() == []
    assert _len_torch_function_stack() == 0
    assert _is_torch_function_mode_enabled() is False
    with outer:
        assert _get_current_function_mode() is outer
        assert _get_current_function_mode_stack() == [outer]
        assert _len_torch_function_stack() == 1
        with inner:
            assert _get_current_function_mode() is inner
            assert _get_current_function_mode_stack() == [outer, inner]
            assert _len_torch_function_stack() == 2
            assert Context().run(_get_current_function_mode_stack) == []
            assert Context().run(_get_current_function_mode) is None
        assert _get_current_function_mode_stack() == [outer]
    assert _get_current_function_mode_stack() == []
    assert _is_torch_function_mode_enabled() is False


def test_mode_push_warning_and_state_restoration():
    """
    Feature: Legacy push API and mismatched context exits.
    Description: Use Mode.push(), pop out of order, and pop an empty stack.
    Expectation: Behavior follows PyTorch: push warns and returns an instance; exits pop the top.
    """
    with pytest.warns(UserWarning, match="Mode.push"):
        pushed = _Mode.push()
    assert isinstance(pushed, _Mode)

    outer, inner = _Mode(), _Mode()
    outer.__enter__()
    inner.__enter__()
    outer.__exit__(None, None, None)
    assert _get_current_function_mode_stack() == [outer]
    inner.__exit__(None, None, None)
    assert _get_current_function_mode_stack() == []
    with pytest.raises(RuntimeError, match="empty mode stack"):
        _Mode().__exit__(None, None, None)


def test_mode_context_restores_after_exception():
    """
    Feature: Exception safety for mode context managers.
    Description: Raise inside nested mode scopes.
    Expectation: The mode stack unwinds completely.
    """
    mode = _Mode()
    with pytest.raises(RuntimeError, match="sentinel"):
        with mode:
            raise RuntimeError("sentinel")
    assert _get_current_function_mode_stack() == []
