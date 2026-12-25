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
"""Torch-compatible ``torch.utils.deterministic`` contracts (N17)."""

# The contract tests exercise the private binding and module state.
# pylint: disable=protected-access

import os
import subprocess
import sys
import types

import pytest

from mindspore import msadapter as msa
from msadapter.utils import deterministic


class _FakeConf:
    """Record MindSpore configuration writes without initializing a device."""

    def __init__(self, value=True):
        self.value = value
        self.calls = []

    def fill_uninitialized_memory(self):
        return self.value

    def set_fill_uninitialized_memory(self, value):
        self.calls.append(value)
        self.value = value


class _FakeBinding:
    """Stand-in for the pybind class exported by ``_c_expression``."""

    def __init__(self, conf):
        self._conf = conf

    def get_instance(self):
        return self._conf


def _bind(monkeypatch, conf):
    """Route the module at the fake process-wide configuration."""
    monkeypatch.setattr(deterministic, "_DeviceManagerConf", _FakeBinding(conf))


def _has_binding():
    """Return whether this build exposes the MindSpore fill switch."""
    binding = deterministic._DeviceManagerConf
    if binding is None:
        return False
    instance = binding.get_instance()
    return (hasattr(instance, "fill_uninitialized_memory")
            and hasattr(instance, "set_fill_uninitialized_memory"))


def test_module_is_exported_from_utils():
    """
    Feature: torch.utils.deterministic namespace.
    Description: Import the adapter utils package and inspect the module identity.
    Expectation: The module is a real module exported as utils.deterministic and the switch is a bool.
    """
    assert isinstance(deterministic, types.ModuleType)
    assert msa.utils.deterministic is deterministic
    assert sys.modules["msadapter.utils.deterministic"] is deterministic
    assert isinstance(deterministic.fill_uninitialized_memory, bool)


def test_torch_explicit_submodule_import_shares_state(tmp_path):
    """
    Feature: torch.utils.deterministic submodule import.
    Description: Import torch.utils.deterministic explicitly through the torch proxy.
    Expectation: The imported module is the canonical module and writes reach MindSpore.
    """
    code = ("from mindspore import msadapter as msa\n"
            "import torch\n"
            "import torch.utils.deterministic as torch_deterministic\n"
            "from torch.utils import deterministic as from_torch_utils\n"
            "canonical = msa.utils.deterministic\n"
            "assert torch_deterministic is canonical\n"
            "assert from_torch_utils is canonical\n"
            "assert torch.utils.deterministic is canonical\n"
            "torch.utils.deterministic.fill_uninitialized_memory = False\n"
            "assert canonical.fill_uninitialized_memory is False\n"
            "torch.utils.deterministic.fill_uninitialized_memory = True\n"
            "assert canonical.fill_uninitialized_memory is True\n")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_switch_defaults_to_true(tmp_path):
    """
    Feature: fill_uninitialized_memory default.
    Description: Read the switch in a fresh interpreter, independent of global state from other tests.
    Expectation: The default matches torch (True).
    """
    code = ("from mindspore import msadapter as msa\n"
            "assert msa.utils.deterministic.fill_uninitialized_memory is True\n")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("value,expected", [(True, True), (False, False)])
def test_values_accept_bool_only(monkeypatch, value, expected):
    """
    Feature: fill_uninitialized_memory assignment conversion.
    Description: Assign boolean values through the process-wide switch.
    Expectation: The boolean value reaches MindSpore unchanged.
    """
    conf = _FakeConf()
    _bind(monkeypatch, conf)
    deterministic.fill_uninitialized_memory = value
    assert conf.calls == [expected]
    assert deterministic.fill_uninitialized_memory is expected


@pytest.mark.parametrize("value", [1, 0, 2, "true", "", None, [True], [], (1,), {}])
def test_non_bool_values_are_rejected(monkeypatch, value):
    """
    Feature: fill_uninitialized_memory type checking.
    Description: Assign values other than bool through the switch.
    Expectation: The setter rejects them and does not write the configuration, matching torch.
    """
    conf = _FakeConf()
    _bind(monkeypatch, conf)
    with pytest.raises(RuntimeError):
        deterministic.fill_uninitialized_memory = value
    assert not conf.calls


def test_init_empty_weights_sequence(monkeypatch):
    """
    Feature: HyperParallel init_empty_weights sequence (N17).
    Description: Save, disable, enter the context and restore the switch as HP does.
    Expectation: Both writes reach MindSpore and the original value is restored.
    """
    conf = _FakeConf()
    _bind(monkeypatch, conf)
    saved = deterministic.fill_uninitialized_memory
    try:
        deterministic.fill_uninitialized_memory = False
        assert deterministic.fill_uninitialized_memory is False
    finally:
        deterministic.fill_uninitialized_memory = saved
    assert conf.calls == [False, True]
    assert deterministic.fill_uninitialized_memory is saved


def test_fallback_without_binding(monkeypatch):
    """
    Feature: switch fallback on builds without the binding.
    Description: Remove the MindSpore configuration and use the module locally.
    Expectation: The switch keeps a process-local value and does not raise.
    """
    saved = deterministic._fallback_fill_uninitialized_memory
    monkeypatch.setattr(deterministic, "_DeviceManagerConf", None)
    monkeypatch.setattr(deterministic, "_fallback_fill_uninitialized_memory", True)
    try:
        assert deterministic.fill_uninitialized_memory is True
        deterministic.fill_uninitialized_memory = False
        assert deterministic.fill_uninitialized_memory is False
        with pytest.raises(RuntimeError):
            deterministic.fill_uninitialized_memory = 1
    finally:
        deterministic._fallback_fill_uninitialized_memory = saved


def test_partial_binding_falls_back(monkeypatch):
    """
    Feature: partial MindSpore binding fallback.
    Description: Expose only the getter, as an older or partial build would.
    Expectation: Reads and writes use the process-local value instead of raising AttributeError.
    """
    class _GetterOnlyConf:
        def fill_uninitialized_memory(self):
            return True

    class _GetterOnlyBinding:
        @staticmethod
        def get_instance():
            return _GetterOnlyConf()

    saved = deterministic._fallback_fill_uninitialized_memory
    monkeypatch.setattr(deterministic, "_DeviceManagerConf", _GetterOnlyBinding())
    monkeypatch.setattr(deterministic, "_fallback_fill_uninitialized_memory", True)
    try:
        assert deterministic.fill_uninitialized_memory is True
        deterministic.fill_uninitialized_memory = False
        assert deterministic.fill_uninitialized_memory is False
    finally:
        deterministic._fallback_fill_uninitialized_memory = saved


def test_binding_takes_precedence_over_fallback(monkeypatch):
    """
    Feature: binding and fallback separation.
    Description: Mutate the switch while a MindSpore binding is present.
    Expectation: Only the binding is written; the fallback value is untouched.
    """
    conf = _FakeConf()
    saved = deterministic._fallback_fill_uninitialized_memory
    _bind(monkeypatch, conf)
    assert deterministic._fallback_fill_uninitialized_memory is saved
    deterministic.fill_uninitialized_memory = False
    assert conf.calls == [False]
    assert deterministic._fallback_fill_uninitialized_memory is saved


@pytest.mark.skipif(not _has_binding(), reason="MindSpore fill switch binding is unavailable in this build")
def test_real_binding_round_trip():
    """
    Feature: real MindSpore configuration binding.
    Description: Disable and restore the switch through the module.
    Expectation: The value reaches DeviceManagerConf and is restored afterwards.
    """
    conf = deterministic._DeviceManagerConf.get_instance()
    original = conf.fill_uninitialized_memory()
    assert isinstance(original, bool)
    try:
        deterministic.fill_uninitialized_memory = False
        assert conf.fill_uninitialized_memory() is False
        deterministic.fill_uninitialized_memory = True
        assert conf.fill_uninitialized_memory() is True
    finally:
        conf.set_fill_uninitialized_memory(original)
    assert conf.fill_uninitialized_memory() is original
