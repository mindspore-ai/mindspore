# Copyright 2024 Huawei Technologies Co., Ltd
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
"""Compare peak memory usage in real and simulated eight-device PyNative ResNet50 runs."""

import os
import re
import shutil
import subprocess
from pathlib import Path
from tests.mark_utils import arg_mark
from tests.st.common.msrun_utils import get_free_port


def check_has_vmm_log(log_file_path):
    with open(log_file_path, 'r', encoding='utf-8') as file:
        for line in file:
            if 'VMM is enabled' in line:
                return
    assert False, f"No VMM log found in log file: {log_file_path}"


def check_log_for_error(log_file_path):
    with open(log_file_path, 'r', encoding='utf-8') as file:
        for line in file:
            if '[ERROR]' in line:
                assert False, f"Error found in log file: {log_file_path}"
    print("No error found in log file: ", log_file_path)


def get_used_max_memory(log_file_path):
    used_peak = 0
    with open(log_file_path, 'r', encoding='utf-8') as file:
        for line in file:
            print(f"log debug: {log_file_path}, {line}", flush=True)
            if "Used peak memory" in line:
                match = re.search(r'\d+', line)
                if match:
                    used_peak = max(used_peak, int(match.group()))
    return used_peak


def check_file_exists_and_not_empty(file_path):
    if not os.path.exists(file_path):
        assert False, f"File '{file_path}' does not exist."
    if os.path.getsize(file_path) == 0:
        assert False, f"File '{file_path}' exists but is empty."
    print(f"File '{file_path}' exists and is not empty.")


def run_resnet(run_dir, dry_run=False):
    """Keep each launch's worker logs and memory trackers together."""
    run_dir.mkdir()
    env = dict(os.environ, GLOG_v="1", MS_ALLOC_CONF="acl_allocator:False,memory_tracker:True")
    command = ["msrun", "--worker_num=8", "--local_worker_num=8", "--master_addr=127.0.0.1", "--join=True"]
    if dry_run:
        env["MS_SIMULATION_LEVEL"] = "1"
        command.append("--sim_level=1")
    else:
        command.append(f"--master_port={get_free_port()}")
    script = Path(__file__).resolve().with_name("test_pynative_resnet.py")
    with (run_dir / "stdout.log").open("w", encoding="utf-8") as log:
        subprocess.run([*command, "python", str(script)], cwd=run_dir, env=env, check=True,
                       stdout=log, stderr=subprocess.STDOUT)


@arg_mark(plat_marks=['platform_ascend910b'],
          level_mark='level0',
          card_mark='allcards')
def test_dry_pynative_resnet50_ascend_8p(tmp_path):
    """
    Feature: PyNative ResNet50 8P
    Description: test PyNative ResNet50 8p with msrun
    Expectation: success, return_code==0
    """
    real_run = tmp_path / "real_run"
    dry_run = tmp_path / "dry_run"
    run_resnet(real_run)
    run_resnet(dry_run, dry_run=True)
    # compare
    check_log_for_error(real_run / "worker_0.log")
    check_log_for_error(dry_run / "worker_0.log")
    check_has_vmm_log(real_run / "worker_0.log")
    dry_run_memory = get_used_max_memory(dry_run / "worker_0.log")
    real_run_memory = get_used_max_memory(real_run / "worker_0.log")
    check_file_exists_and_not_empty(dry_run / "rank_0/tracker_graph.ir")
    check_file_exists_and_not_empty(real_run / "rank_0/tracker_graph.ir")
    print("dry_run_memory: ", dry_run_memory)
    print("real_run_memory: ", real_run_memory)
    assert dry_run_memory == real_run_memory
    shutil.rmtree(real_run)
    shutil.rmtree(dry_run)
