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
"""PyTorch-compatible dispatch-mode stack inspection helpers."""
# pylint: disable=wrong-import-order

# These tests intentionally exercise private torch/msadapter dispatch helpers.
# pylint: disable=protected-access

from contextvars import Context

import pytest

import mindspore.msadapter  # noqa: F401  # pylint: disable=unused-import  installs the Torch proxy
from mindspore.msadapter.utils import _python_dispatch as msa_dispatch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes, \
    _get_current_dispatch_mode_stack


class _Mode(TorchDispatchMode):
    """Minimal mode used to observe stack ordering."""


def test_dispatch_mode_stack_returns_outermost_to_innermost_snapshot():
    """
    Feature: Dispatch mode stack inspection.
    Description: Enter two modes and inspect the stack through the Torch import path.
    Expectation: The returned list matches stack order and mutating it does not change state.
    """
    outer, inner = _Mode(), _Mode()
    assert _get_current_dispatch_mode_stack is msa_dispatch._get_current_dispatch_mode_stack
    assert _get_current_dispatch_mode_stack() == []
    with outer:
        assert _get_current_dispatch_mode_stack() == [outer]
        with inner:
            snapshot = _get_current_dispatch_mode_stack()
            assert snapshot == [outer, inner]
            snapshot.clear()
            assert _get_current_dispatch_mode_stack() == [outer, inner]
        assert _get_current_dispatch_mode_stack() == [outer]
    assert _get_current_dispatch_mode_stack() == []


def test_disable_current_modes_hides_and_restores_nested_modes():
    """
    Feature: Temporary dispatch-mode suppression.
    Description: Disable modes inside nested contexts and raise from the inner context.
    Expectation: All active modes disappear inside and are restored in reverse order on exit.
    """
    outer, inner = _Mode(), _Mode()
    with outer, inner:
        with _disable_current_modes() as disabled:
            assert disabled == [inner, outer]
            assert _get_current_dispatch_mode_stack() == []
            with pytest.raises(RuntimeError, match="sentinel"):
                with _disable_current_modes() as nested_disabled:
                    assert nested_disabled == []
                    assert _get_current_dispatch_mode_stack() == []
                    raise RuntimeError("sentinel")
            assert _get_current_dispatch_mode_stack() == []
        assert _get_current_dispatch_mode_stack() == [outer, inner]
    assert _get_current_dispatch_mode_stack() == []
    with _disable_current_modes() as disabled:
        assert disabled == []


def test_disable_current_modes_supports_decorator_and_context_isolation():
    """
    Feature: Decorator and context-local semantics.
    Description: Decorate a function and run it in a separate contextvar context.
    Expectation: The decorator clears modes only for its call, and each context keeps its own stack.
    """
    mode = _Mode()

    @_disable_current_modes()
    def observe():
        return _get_current_dispatch_mode_stack()

    with mode:
        assert observe() == []
        assert _get_current_dispatch_mode_stack() == [mode]
        assert Context().run(_get_current_dispatch_mode_stack) == []
        assert _get_current_dispatch_mode_stack() == [mode]
        with pytest.raises(ValueError, match="failure"):
            observe_with_error = _disable_current_modes()(lambda: (_ for _ in ()).throw(ValueError("failure")))
            observe_with_error()
        assert _get_current_dispatch_mode_stack() == [mode]
    assert _get_current_dispatch_mode_stack() == []
