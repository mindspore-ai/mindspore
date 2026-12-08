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
"""Torch-compatible ``npu.matmul`` precision switch contracts (N16)."""

# The contract tests exercise the private switch class and its Ascend binding.
# The adapter must be imported before its canonical alias.
# pylint: disable=protected-access,wrong-import-order

import logging
from unittest.mock import patch

import pytest

from mindspore import msadapter as msa
from msadapter.cuda import _matmul as matmul_module


class _FakePrecisionConf:
    """Record Ascend HF32 configuration writes without initializing a device."""

    def __init__(self, value="", context=""):
        self.value = value
        self.context = context
        self.calls = []

    def matmul_allow_hf32(self):
        return self.value if self.value else self.context

    def set_matmul_allow_hf32(self, value):
        self.calls.append(value)
        self.value = value

    def is_matmul_allow_hf32_configured(self):
        return self.value != ""


def _fake_binding(precision_conf):
    """Return a stand-in for the pybind class exported by ``_c_expression``."""
    class _Binding:
        @staticmethod
        def get_instance():
            return precision_conf

    return _Binding


def _switch():
    """Return an isolated switch object so tests do not share global state."""
    return matmul_module._allowHF32Matmul()


def _warnings(caplog):
    """Return captured records at WARNING or above."""
    return [record for record in caplog.records if record.levelno >= logging.WARNING]


def test_npu_matmul_namespace_and_defaults():
    """
    Feature: torch.npu.matmul namespace.
    Description: Import the adapter frontend and inspect the npu alias of the cuda module.
    Expectation: npu.matmul exposes allow_hf32 and the torch BF16 reduction switch as bool, and
        keeps the CUDA-only allow_tf32 name out.
    """
    assert msa.npu is msa.cuda
    assert msa.npu.matmul is msa.cuda.matmul
    assert isinstance(msa.npu.matmul, matmul_module._allowHF32Matmul)
    assert isinstance(msa.npu.matmul.allow_hf32, bool)
    assert isinstance(msa.npu.matmul.allow_bf16_reduced_precision_reduction, bool)
    assert not hasattr(msa.npu.matmul, "allow_tf32")


def test_exported_instance_writes_backend():
    """
    Feature: torch.npu.matmul.allow_hf32.
    Description: Assign a different value through the namespace object exposed by the frontend.
    Expectation: The assignment reaches the Ascend precision binding with the encoded value.
    """
    precision_conf = _FakePrecisionConf()
    with patch.object(matmul_module, "_AscendOpPrecisionConf", _fake_binding(precision_conf)):
        msa.npu.matmul.allow_hf32 = True
    assert precision_conf.calls == ["1"]
    assert precision_conf.value == "1"


def test_high_precision_bf16_setup_sequence():
    """
    Feature: HyperParallel BF16 high-precision setup (N16).
    Description: Execute the corrected torch_npu assignments from enable_high_precision_for_bf16.
    Expectation: Both assignments succeed; only the HF32 switch reaches the Ascend binding, and the
        no-op HF32 write leaves the one-shot public configuration unused.
    """
    precision_conf = _FakePrecisionConf()
    switch = msa.npu.matmul
    original_reduction = switch.allow_bf16_reduced_precision_reduction
    try:
        with patch.object(matmul_module, "_AscendOpPrecisionConf", _fake_binding(precision_conf)):
            switch.allow_hf32 = False
            switch.allow_bf16_reduced_precision_reduction = False
            assert switch.allow_hf32 is False
            assert switch.allow_bf16_reduced_precision_reduction is False
    finally:
        switch.allow_bf16_reduced_precision_reduction = original_reduction
    assert not precision_conf.calls
    assert precision_conf.is_matmul_allow_hf32_configured() is False


def test_noop_assignment_keeps_public_configuration_unused():
    """
    Feature: torch.npu.matmul.allow_hf32 no-op write.
    Description: Assign False while the effective Ascend setting is already False.
    Expectation: The backend is not written and is_matmul_allow_hf32_configured() remains False.
    """
    precision_conf = _FakePrecisionConf()
    switch = _switch()
    with patch.object(matmul_module, "_AscendOpPrecisionConf", _fake_binding(precision_conf)):
        switch.allow_hf32 = False
        assert switch.allow_hf32 is False
    assert not precision_conf.calls
    assert precision_conf.is_matmul_allow_hf32_configured() is False


@pytest.mark.parametrize("value,encoded,initial",
                         [(True, "1", ""), (False, "0", "1"), (1, "1", ""), (0, "0", "1")])
def test_allow_hf32_maps_each_assignment(value, encoded, initial):
    """
    Feature: torch.npu.matmul.allow_hf32.
    Description: Assign bool and 0/1 values that differ from the effective backend setting.
    Expectation: Each value is encoded as the MindSpore HF32 string and read back as a bool.
    """
    precision_conf = _FakePrecisionConf(initial)
    switch = _switch()
    with patch.object(matmul_module, "_AscendOpPrecisionConf", _fake_binding(precision_conf)):
        switch.allow_hf32 = value
        assert precision_conf.calls == [encoded]
        assert switch.allow_hf32 is bool(value)


@pytest.mark.parametrize("stored,expected", [("", False), ("0", False), ("1", True)])
def test_allow_hf32_getter_maps_ascend_values(stored, expected):
    """
    Feature: torch.npu.matmul.allow_hf32 read path.
    Description: Present unset, disabled and enabled Ascend configuration values.
    Expectation: Unset and "0" read as False; "1" reads as True.
    """
    precision_conf = _FakePrecisionConf(stored)
    switch = _switch()
    with patch.object(matmul_module, "_AscendOpPrecisionConf", _fake_binding(precision_conf)):
        assert switch.allow_hf32 is expected


def test_allow_hf32_is_repeatable(caplog):
    """
    Feature: torch.npu.matmul.allow_hf32 mutation contract.
    Description: Toggle the switch True, False, True in one process.
    Expectation: Every assignment reaches the binding, the adapter does not inherit the one-shot
        guard, and its own consecutive writes do not warn.
    """
    caplog.set_level(logging.WARNING, logger=matmul_module.__name__)
    precision_conf = _FakePrecisionConf()
    switch = _switch()
    with patch.object(matmul_module, "_AscendOpPrecisionConf", _fake_binding(precision_conf)):
        switch.allow_hf32 = True
        switch.allow_hf32 = False
        switch.allow_hf32 = True
        assert precision_conf.calls == ["1", "0", "1"]
        assert switch.allow_hf32 is True
    assert not _warnings(caplog)


def test_same_value_assignment_is_silent(caplog):
    """
    Feature: torch.npu.matmul.allow_hf32 repeated same-value assignment.
    Description: Assign True twice after an effective write.
    Expectation: The second assignment does not write the backend or emit a warning.
    """
    caplog.set_level(logging.WARNING, logger=matmul_module.__name__)
    precision_conf = _FakePrecisionConf()
    switch = _switch()
    with patch.object(matmul_module, "_AscendOpPrecisionConf", _fake_binding(precision_conf)):
        switch.allow_hf32 = True
        switch.allow_hf32 = True
    assert precision_conf.calls == ["1"]
    assert not _warnings(caplog)


def test_override_of_explicit_value_warns(caplog):
    """
    Feature: torch.npu.matmul.allow_hf32 override of an explicit setting.
    Description: Assign False while Ascend already holds an explicit True.
    Expectation: The assignment still wins, and a warning reports the override.
    """
    caplog.set_level(logging.WARNING, logger=matmul_module.__name__)
    precision_conf = _FakePrecisionConf("1")
    switch = _switch()
    with patch.object(matmul_module, "_AscendOpPrecisionConf", _fake_binding(precision_conf)):
        switch.allow_hf32 = False
    assert precision_conf.calls == ["0"]
    assert switch.allow_hf32 is False
    assert any("overrides the explicit Ascend Matmul HF32 setting" in record.getMessage()
               for record in _warnings(caplog))


def test_noop_then_override_of_ascend_config_value_warns(caplog):
    """
    Feature: torch.npu.matmul.allow_hf32 with a value supplied through ascend_config.
    Description: Assign the effective value, then assign a different value while the member is unconfigured.
    Expectation: The no-op leaves the backend untouched; the later override writes and warns.
    """
    caplog.set_level(logging.WARNING, logger=matmul_module.__name__)
    precision_conf = _FakePrecisionConf(context="1")
    switch = _switch()
    with patch.object(matmul_module, "_AscendOpPrecisionConf", _fake_binding(precision_conf)):
        switch.allow_hf32 = True
        assert not precision_conf.calls
        switch.allow_hf32 = False
    assert precision_conf.calls == ["0"]
    assert any("overrides the explicit Ascend Matmul HF32 setting" in record.getMessage()
               for record in _warnings(caplog))


@pytest.mark.parametrize("value", ["true", 2, -1, 1.5, None, [True], (1,)])
def test_allow_hf32_rejects_invalid_values(value):
    """
    Feature: torch.npu.matmul.allow_hf32 validation.
    Description: Assign values that are neither bool nor 0/1.
    Expectation: TypeError is raised and the backend is not written.
    """
    precision_conf = _FakePrecisionConf()
    switch = _switch()
    with patch.object(matmul_module, "_AscendOpPrecisionConf", _fake_binding(precision_conf)):
        with pytest.raises(TypeError):
            switch.allow_hf32 = value
    assert not precision_conf.calls


def test_allow_hf32_falls_back_without_ascend_binding():
    """
    Feature: torch.npu.matmul.allow_hf32 on builds without Ascend.
    Description: Remove the precision binding and use the switch.
    Expectation: The switch keeps a process-local value and does not raise.
    """
    switch = _switch()
    with patch.object(matmul_module, "_AscendOpPrecisionConf", None):
        assert switch.allow_hf32 is False
        switch.allow_hf32 = True
        assert switch.allow_hf32 is True
        switch.allow_hf32 = 0
        assert switch.allow_hf32 is False


def test_bf16_reduction_is_compatibility_only():
    """
    Feature: torch.npu.matmul.allow_bf16_reduced_precision_reduction.
    Description: Read the default and assign bool and 0/1 values.
    Expectation: Default is True, values round-trip as bool, and no backend is written.
    """
    precision_conf = _FakePrecisionConf()
    switch = _switch()
    with patch.object(matmul_module, "_AscendOpPrecisionConf", _fake_binding(precision_conf)):
        assert switch.allow_bf16_reduced_precision_reduction is True
        for value, expected in ((False, False), (0, False), (True, True), (1, True)):
            switch.allow_bf16_reduced_precision_reduction = value
            assert switch.allow_bf16_reduced_precision_reduction is expected
    assert not precision_conf.calls


@pytest.mark.parametrize("value", ["false", 2, -1, 1.5, None, [False], (0,)])
def test_bf16_reduction_rejects_invalid_values(value):
    """
    Feature: torch.npu.matmul.allow_bf16_reduced_precision_reduction validation.
    Description: Assign values that are neither bool nor 0/1.
    Expectation: TypeError is raised.
    """
    switch = _switch()
    with pytest.raises(TypeError):
        switch.allow_bf16_reduced_precision_reduction = value


def test_switches_are_independent():
    """
    Feature: npu.matmul switch isolation.
    Description: Toggle each switch and inspect the other.
    Expectation: allow_hf32 and allow_bf16_reduced_precision_reduction never affect each other.
    """
    precision_conf = _FakePrecisionConf()
    switch = _switch()
    with patch.object(matmul_module, "_AscendOpPrecisionConf", _fake_binding(precision_conf)):
        switch.allow_hf32 = True
        switch.allow_bf16_reduced_precision_reduction = False
        assert switch.allow_hf32 is True
        assert switch.allow_bf16_reduced_precision_reduction is False
        switch.allow_hf32 = False
        assert switch.allow_bf16_reduced_precision_reduction is False
    assert precision_conf.calls == ["1", "0"]


@pytest.mark.skipif(matmul_module._AscendOpPrecisionConf is None,
                    reason="Ascend precision binding is unavailable in this build")
def test_allow_hf32_backend_round_trip():
    """
    Feature: torch.npu.matmul.allow_hf32 against the real Ascend binding.
    Description: Write both values into AscendOpPrecisionConf and read them back, then restore.
    Expectation: The binding stores "1"/"0", a no-op write leaves the one-shot configuration
        unused, and the restore returns both the value and the configured flag to the
        original state, including a value supplied through ascend_config.
    """
    precision_conf = matmul_module._AscendOpPrecisionConf.get_instance()
    original = precision_conf.matmul_allow_hf32()
    original_enabled = original == "1"
    original_configured = precision_conf.is_matmul_allow_hf32_configured()
    switch = _switch()
    try:
        if not original_enabled:
            switch.allow_hf32 = False
            assert precision_conf.matmul_allow_hf32() == original
            assert precision_conf.is_matmul_allow_hf32_configured() is original_configured
        switch.allow_hf32 = True
        assert precision_conf.matmul_allow_hf32() == "1"
        assert switch.allow_hf32 is True
        switch.allow_hf32 = False
        assert precision_conf.matmul_allow_hf32() == "0"
        assert switch.allow_hf32 is False
    finally:
        # An empty member is the unconfigured state; it also lets the getter fall
        # back to a value supplied through ascend_config.
        precision_conf.set_matmul_allow_hf32(original if original_configured else "")
    assert precision_conf.matmul_allow_hf32() == original
    assert precision_conf.is_matmul_allow_hf32_configured() is original_configured
