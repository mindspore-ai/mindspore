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
"""Isolate the Torch import proxy from the main test interpreter."""
from pathlib import Path
import subprocess
import sys

import pytest

from tests.mark_utils import arg_mark


@pytest.mark.usefixtures("msadapter_subprocess_env")
@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard")
def test_sparse_adam():
    """
    Feature: CPU row-sparse optimizer.
    Description: Run the proxy tests using a clean interpreter.
    Expectation: Duplicate rows and masked updates preserve sparse Adam semantics.
    """
    runner = Path(__file__).with_name("run_sparse_adam.py")
    subprocess.run([sys.executable, "-m", "pytest", "-q", str(runner)], check=True, timeout=180)
