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
"""Run MSAdapter SGD in an isolated Torch frontend."""

from pathlib import Path
import subprocess
import sys

import pytest

from tests.mark_utils import arg_mark


pytestmark = pytest.mark.usefixtures("msadapter_subprocess_env")


def _run_sgd(backend):
    runner = Path(__file__).with_name("run_sgd.py")
    subprocess.run([sys.executable, str(runner), backend], check=True, timeout=180)


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard")
def test_msadapter_sgd_cpu():
    """
    Feature: MSAdapter SGD on CPU.
    Description: Run consecutive updates with and without momentum and missing gradients.
    Expectation: Parameter values and persistent momentum match PyTorch.
    """
    _run_sgd("CPU")


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="onecard")
def test_msadapter_sgd_ascend():
    """
    Feature: MSAdapter SGD on Ascend.
    Description: Update NPU parameters with hand-written gradients and a scalar learning rate.
    Expectation: Updates are visible through aliases and preserve gradient values.
    """
    _run_sgd("Ascend")
