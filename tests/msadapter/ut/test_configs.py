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
"""SoC capability checks in MSAdapter configuration."""

import pytest

from mindspore import msadapter as msa


@pytest.mark.parametrize("soc, expected", [
    ("ascend910b", True),
    ("ascend910_93", True),
    ("ascend950", True),
    ("ascend960", True),
    ("Ascend950PR_9599", True),
    ("ascend910", False),
    ("ascend310p", False),
    ("ascend310b", False),
    ("", False),
])
def test_support_bf16_by_soc_generation(soc, expected, monkeypatch):
    """
    Feature: BF16 support by Ascend SoC generation.
    Description: Check the legacy SoC list and the numeric generation threshold at Ascend 950.
    Expectation: Legacy 910b/910_93 and generations >= 950 support BF16, older SoCs do not.
    """
    monkeypatch.setattr(msa.configs, "soc_version", lambda: soc)
    monkeypatch.delattr(msa.configs.support_bf16, "flag", raising=False)

    assert msa.configs.support_bf16() is expected
