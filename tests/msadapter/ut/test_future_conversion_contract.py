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
"""Contract tests for the ``torch.__future__`` conversion switches.

Upstream libraries use these switches as an assertion of intent: they enable
``swap_module_params_on_conversion`` before converting a module, then verify that every
parameter is still the object they held before. The switch therefore has to exist on the
package (``torch.__future__`` is resolved as an attribute, not imported by the caller) and
the conversion has to honour it.
"""

# These tests deliberately probe private torch/msadapter symbols.
# pylint: disable=protected-access

import sys

from mindspore import msadapter  # noqa: F401  # pylint: disable=unused-import
import msadapter.__future__ as msa_future


SWITCHES = (
    ("swap", "set_swap_module_params_on_conversion", "get_swap_module_params_on_conversion"),
    ("overwrite", "set_overwrite_module_params_on_conversion",
     "get_overwrite_module_params_on_conversion"),
)


def test_module_is_reachable_as_a_package_attribute():
    """
    Feature: torch.__future__ attribute access.
    Description: Upstream code writes torch.__future__.get_...() without importing the
        submodule itself, so the attribute must exist right after the package is imported.
    Expectation: The attribute is this module and resolves through the Torch proxy too.
    """
    import torch

    assert isinstance(msa_future, type(sys))
    assert msa_future.__name__ == "msadapter.__future__"
    assert getattr(msadapter, "__future__", None) is msa_future
    assert torch.__future__ is msa_future


def test_module_is_not_the_stdlib_future_import():
    """
    Feature: no shadowing of the language feature module.
    Description: ``from __future__ import annotations`` must keep resolving to the stdlib
        module even though a sibling module with the same short name now exists.
    Expectation: The two module objects are distinct and the stdlib one is still imported.
    """
    # Imported here rather than at module level: the statement is only valid as the first
    # statement of a file, so it is reached through importlib instead.
    import importlib

    stdlib_future = importlib.import_module("__future__")
    assert stdlib_future is not msa_future
    assert getattr(stdlib_future, "annotations", None) is not None


def test_switches_default_to_false():
    """
    Feature: default conversion policy.
    Description: Torch defaults both switches to False, which means "keep the current
        in-place behaviour unless the caller asks for something else".
    Expectation: Both getters return False on a fresh process.
    """
    assert msa_future.get_swap_module_params_on_conversion() is False
    assert msa_future.get_overwrite_module_params_on_conversion() is False


def test_switches_round_trip():
    """
    Feature: switch set/get.
    Description: Each setter stores the exact value the getter then returns.
    Expectation: True and False both survive the round trip, and the value is per-module.
    """
    for _, setter_name, getter_name in SWITCHES:
        setter = getattr(msa_future, setter_name)
        getter = getattr(msa_future, getter_name)
        original = getter()

        setter(True)
        assert getter() is True
        setter(False)
        assert getter() is False

        setter(original)


def test_switch_functions_are_not_borrowed_from_torch():
    """
    Feature: own implementation.
    Description: A re-export of some other object would make the switch shared with an
        unrelated policy holder; MSAdapter keeps its own state.
    Expectation: Every function lives in this module.
    """
    for _, setter_name, getter_name in SWITCHES:
        for name in (setter_name, getter_name):
            function = getattr(msa_future, name)
            assert function.__module__ == "msadapter.__future__"
            assert function.__code__.co_filename == msa_future.__file__


def test_swap_switch_keeps_parameter_identity_across_conversion():
    """
    Feature: conversion policy contract used by upstream libraries.
    Description: Upstream enables swap_module_params_on_conversion, converts a module and
        then asserts that no parameter object was replaced. ``Module._apply`` writes
        through ``param.data``, so the guarantee holds for either switch value; the
        disabled run is the control that keeps a broken ``_apply`` from passing unnoticed.
    Expectation: Both runs keep every id() and produce the same outcome, and the
        conversion still changes the dtype.
    """
    import torch
    from msadapter import nn

    observed = {}
    initial = torch.__future__.get_swap_module_params_on_conversion()
    for enabled in (False, True):
        previous = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(enabled)
        try:
            model = nn.Linear(4, 3).to(torch.float32)
            dtype_before = model.weight.dtype
            ids_before = [id(param) for param in model.parameters()]
            model.to(torch.float16)
            kept_identity = [id(param) for param in model.parameters()] == ids_before
        finally:
            torch.__future__.set_swap_module_params_on_conversion(previous)
        observed[enabled] = (kept_identity, dtype_before, model.weight.dtype)

    # Identity is preserved unconditionally, so enabling the switch is not visible here.
    assert observed[False][0] is True
    assert observed[True][0] is True
    assert observed[False] == observed[True]
    assert observed[True][1] == torch.float32
    assert observed[True][2] == torch.float16
    assert torch.__future__.get_swap_module_params_on_conversion() is initial


def test_switch_state_is_process_global():
    """
    Feature: switch scope.
    Description: Torch documents the switches as process-global, not thread-local, so a
        worker thread or a re-import must observe the same value.
    Expectation: Two read paths see one stored value.
    """
    import importlib
    import threading

    original = msa_future.get_swap_module_params_on_conversion()
    msa_future.set_swap_module_params_on_conversion(True)
    observed = []
    try:
        worker = threading.Thread(
            target=lambda: observed.append(msa_future.get_swap_module_params_on_conversion())
        )
        worker.start()
        worker.join()
        reimported = importlib.import_module("msadapter.__future__")
        assert observed == [True]
        assert reimported.get_swap_module_params_on_conversion() is True
        assert reimported is msa_future
    finally:
        msa_future.set_swap_module_params_on_conversion(original)
