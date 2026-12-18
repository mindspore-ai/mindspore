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
"""Contract tests for the ``torch._C._FunctionBase`` alias in ``msadapter._C``."""

# These tests deliberately probe private torch/msadapter symbols.
# pylint: disable=protected-access

import types

import pytest

# The merged frontend is reached through the MindSpore namespace. Importing it also registers the
# ``msadapter`` alias and the Torch proxy used by the annotation test.
import mindspore
from mindspore import msadapter  # noqa: F401  # pylint: disable=unused-import
import msadapter._C as msa_c


def test_function_base_is_native_type():
    """
    Feature: torch._C._FunctionBase name parity.
    Description: msadapter._C exposes _FunctionBase bound to the native C-level FunctionBase type.
    Expectation: The alias is a type and is the very object of mindspore._c_expression.FunctionBase.
    """
    assert isinstance(msa_c._FunctionBase, type)
    assert msa_c._FunctionBase is mindspore._c_expression.FunctionBase


def test_function_base_is_not_a_placeholder():
    """
    Feature: torch._C._FunctionBase name parity.
    Description: Each assertion below rejects one concrete degenerate form that this alias has taken,
        or could take, instead of the native C-level type.
    Expectation: None, a module object, types.FunctionType, and any Python-subclass substitute are rejected.

    Note: ``assert value is not types.FunctionType`` is NOT a tautology. ``value`` is a module
    attribute that any code can rebind, and the alias really was bound to ``types.FunctionType``
    during the earlier diagnostic workaround, so this assertion is the regression guard for that
    exact failure. Do not replace it with a ``__module__`` check: the native type has no dotted
    ``tp_name`` (``mindspore/ccsrc/pynative/backward/hook/function_py.cc`` registers it as
    ``"FunctionBase"``), so ``PyType_Ready`` sets its ``__module__`` to ``builtins`` rather than
    ``mindspore._c_expression``.
    """
    value = msa_c._FunctionBase
    assert value is not types.FunctionType
    assert value is not None
    assert not isinstance(value, types.ModuleType)
    # The native type is a bare C type: it has no Python base class at all. A Python-level
    # substitute (e.g. mindspore.common._grad_function._Function) would show up here as an extra
    # entry in the MRO, so this pins "C-level, not a Python subclass" structurally.
    assert value.__mro__ == (value, object)


def test_python_function_is_a_direct_subclass_of_the_alias():
    """
    Feature: autograd class-hierarchy parity.
    Description: MindSpore mirrors torch's layering: a C-level base type plus a Python subclass of it.
    Expectation: _Function inherits from the alias directly, and the alias is not itself _Function.
    """
    from mindspore.common._grad_function import _Function

    assert msa_c._FunctionBase is not _Function
    assert _Function.__bases__ == (msa_c._FunctionBase,)


def test_alias_apply_is_the_c_level_entry():
    """
    Feature: C-level engine entry point.
    Description: torch._C._FunctionBase.apply is implemented in C, so it is a classmethod_descriptor.
    Expectation: The alias exposes a C classmethod descriptor, while the Python subclass wraps it.
    """
    import inspect

    assert isinstance(msa_c._FunctionBase.__dict__["apply"], types.ClassMethodDescriptorType)
    assert inspect.ismethoddescriptor(msa_c._FunctionBase.__dict__["apply"])
    assert not isinstance(msa_c._FunctionBase.__dict__["apply"], classmethod)


def test_function_base_does_not_carry_ctx_api():
    """
    Feature: autograd class-hierarchy parity.
    Description: Torch keeps the ctx user API on FunctionCtx, not on _FunctionBase.
    Expectation: The native FunctionBase exposes none of the ctx helpers, so the two layers stay separate.
    """
    ctx_api = [
        name for name in (
            "save_for_backward",
            "save_for_forward",
            "mark_dirty",
            "mark_shared_storage",
            "mark_non_differentiable",
            "set_materialize_grads",
        ) if name in getattr(msa_c._FunctionBase, "__dict__", {})
    ]
    assert ctx_api == []


def test_annotation_referencing_function_base_evaluates():
    """
    Feature: import-time annotation evaluation.
    Description: Upstream libraries annotate parameters as torch._C._FunctionBase, evaluated at def time.
    Expectation: Such a definition succeeds and the annotation resolves to the native FunctionBase type.
    """
    import torch

    namespace = {"torch": torch}
    source = (
        "class _Probe:\n"
        "    @classmethod\n"
        "    def __torch_function__(cls, func: torch._C._FunctionBase, types_=None,\n"
        "                           args=(), kwargs=None):\n"
        "        return func\n"
    )
    exec(compile(source, "<function-base-annotation>", "exec"), namespace)  # pylint: disable=exec-used
    annotation = namespace["_Probe"].__torch_function__.__annotations__["func"]
    assert annotation is msa_c._FunctionBase


def test_autograd_function_hierarchy_unchanged():
    """
    Feature: autograd class hierarchy stability.
    Description: Adding the _FunctionBase alias must not reshape msadapter.autograd.Function.
    Expectation: The MRO stays Function -> _Function -> FunctionBase -> object.
    """
    from msadapter.autograd.function import Function

    assert [cls.__name__ for cls in Function.__mro__] == [
        "Function", "_Function", "FunctionBase", "object",
    ]
    assert issubclass(Function, msa_c._FunctionBase)


@pytest.mark.parametrize("attr", ["_FunctionBase"])
def test_alias_reachable_through_torch_proxy(attr):
    """
    Feature: two read paths, one object.
    Description: Upstream code writes torch._C._FunctionBase, which the proxy resolves to msadapter._C.
    Expectation: The proxy path and the real module path return the same object.
    """
    import torch

    assert getattr(torch._C, attr) is getattr(msa_c, attr)
