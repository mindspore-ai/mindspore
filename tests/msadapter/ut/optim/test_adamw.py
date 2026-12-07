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
"""Run MSAdapter AdamW regressions in a fresh Torch compatibility process."""

from pathlib import Path
import subprocess
import sys

import pytest

from tests.mark_utils import arg_mark


pytestmark = pytest.mark.usefixtures("msadapter_subprocess_env")


def _run_adamw_tests(backend):
    runner = Path(__file__).with_name("run_adamw.py")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(runner), "-k", backend],
        capture_output=True, text=True, check=False, timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard")
def test_msadapter_adamw_cpu():
    """
    Feature: MSAdapter AdamW on CPU.
    Description: Step with absent gradients before and after state initialization.
    Expectation: Only parameters with gradients and their states update.
    """
    _run_adamw_tests("cpu")


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="onecard")
def test_msadapter_fused_adamw_ascend():
    """
    Feature: MSAdapter fused AdamW on Ascend.
    Description: Update multiple parameters and exercise low-precision and validation paths.
    Expectation: Each parameter uses its own state and invalid inputs are rejected.
    """
    _run_adamw_tests("ascend")
