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
"""Check optional memory metadata for the shared platform-marking helper."""
from types import SimpleNamespace

import numpy as np
import pytest

from tests import mark_utils


@pytest.fixture(name="marked_case")
def fixture_marked_case(monkeypatch, tmp_path):
    """Record metadata under a temporary root and preserve the NumPy RNG state."""
    def case():
        return "case-result"

    case.__qualname__ = "sample_case"
    source = tmp_path / "tests" / "test_case.py"
    source.parent.mkdir()
    monkeypatch.setattr(mark_utils, "inspect", SimpleNamespace(getfile=lambda _: str(source)))
    monkeypatch.setattr(mark_utils, "shutil", SimpleNamespace(which=lambda _: "/test/npu-smi"))
    state = np.random.get_state()
    try:
        yield case, tmp_path / "tests_mark_info.txt"
    finally:
        np.random.set_state(state)


@pytest.mark.parametrize("level", ["level0", "level1"])
def test_arg_mark_without_memory(marked_case, level):
    """
    Feature: Optional memory metadata.
    Description: Mark an Ascend single-card case without declaring memory usage.
    Expectation: Platform selection works and no memory metadata is emitted.
    """
    case, metadata = marked_case
    decorated = mark_utils.arg_mark(
        plat_marks=["platform_ascend910b"], level_mark=level, card_mark="onecard"
    )(case)
    assert decorated() == "case-result"
    assert {mark.name for mark in decorated.pytestmark} == {"platform_ascend910b", level, "onecard"}
    assert not metadata.exists()


@pytest.mark.parametrize("level", ["level0", "level1"])
def test_arg_mark_with_memory(marked_case, level):
    """
    Feature: Existing memory metadata.
    Description: Mark an Ascend single-card case with declared memory usage.
    Expectation: The memory marker and profiling record retain the supplied value.
    """
    case, metadata = marked_case
    decorated = mark_utils.arg_mark(
        plat_marks=["platform_ascend910b"], level_mark=level, card_mark="onecard", mem_peak=64.0
    )(case)
    marks = {mark.name: mark for mark in decorated.pytestmark}
    assert marks["mem_peak"].args == (64.0,)
    text = metadata.read_text()
    assert "tests/test_case.py::sample_case" in text
    assert f",{level},onecard,64.0" in text


@pytest.mark.parametrize("level", ["level0", "level1"])
def test_arg_mark_rejects_explicit_zero_memory(level):
    """
    Feature: Declared memory validation.
    Description: Supply an explicit zero peak for an Ascend single-card case.
    Expectation: The existing invalid-value error remains available.
    """
    with pytest.raises(ValueError, match="wrong mem_peak value"):
        mark_utils.arg_mark(
            plat_marks=["platform_ascend910b"], level_mark=level, card_mark="onecard", mem_peak=0
        )
