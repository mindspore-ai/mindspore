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
"""Check that a fresh scheduler process can import the embedded adapter."""

import os
from pathlib import Path
import subprocess
import sys

from tests.mark_utils import arg_mark

import mindspore as ms


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_scheduler_help(tmp_path):
    """
    Feature: Standalone distributed scheduler.
    Description: Parse scheduler arguments before worker-side adapter aliases are installed.
    Expectation: A fresh interpreter displays the scheduler options without initializing communication.
    """
    package = Path(ms.__file__).resolve().parent
    script = package / "msadapter" / "distributed" / "scheduler_init.py"
    env = dict(os.environ, PYTHONPATH=str(package.parent), PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, str(script), "--help"], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=90, check=False)
    assert result.returncode == 0, result.stderr
    assert "--rank_size" in result.stdout

    env.update(MASTER_ADDR="localhost", MASTER_PORT="23456")
    probe = """
import runpy
import sys

resolve = runpy.run_path(sys.argv[1])["_get_host_and_ip"]
assert resolve("tcp://127.0.0.1:12345") == ("127.0.0.1", 12345)
assert "mindspore.msadapter.distributed.distributed_c10d" not in sys.modules
assert resolve("env://") == ("localhost", 23456)
"""
    result = subprocess.run([sys.executable, "-c", probe, str(script)], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=90, check=False)
    assert result.returncode == 0, result.stderr
