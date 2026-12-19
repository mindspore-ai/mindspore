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

"""Test environment refresh for built-in Ascend custom operators."""

import os
from unittest import mock

from mindspore.run_check import _check_version
from mindspore.run_check._check_version import AscendEnvChecker, _ascend_custom_op_paths


def test_ascend_custom_op_paths_refresh(tmp_path):
    """
    Feature: Ascend custom operator paths.
    Description: Resolve a linked plugin directory and retarget one leaf between calls.
    Expectation: Preserve directory order, resolve current links and keep absent paths.
    """
    tmp_path = tmp_path.resolve()
    package = tmp_path / "package"
    installed = package / "run_check"
    installed.mkdir(parents=True)
    run_check = tmp_path / "linked_run_check"
    run_check.symlink_to(installed, target_is_directory=True)
    plugin = package / "lib" / "plugin"
    plugin.mkdir(parents=True)
    root = tmp_path / "operators"
    root.mkdir()
    (plugin / "ascend").symlink_to(root, target_is_directory=True)
    (root / "custom_ascendc_910b").mkdir()
    (root / "custom_aicpu_ops").symlink_to("missing", target_is_directory=True)
    link = root / "custom_aicore_ops"
    with mock.patch.object(_check_version, "__file__", str(run_check / "_check_version.py")):
        for name in ("first", "second"):
            (root / name).mkdir()
            link.symlink_to(name, target_is_directory=True)
            expected = [str(root / entry) for entry in ("custom_ascendc_910b", name, "missing")]
            assert _ascend_custom_op_paths() == expected
            link.unlink()


def test_ascend_set_env_reloads_vendor_priority(tmp_path):
    """
    Feature: Ascend environment refresh.
    Description: Change the vendor configuration after setting the environment twice.
    Expectation: Preserve existing paths, append in priority order and avoid duplicate entries.
    """
    vendors = tmp_path / "vendors"
    vendors.mkdir()
    config = vendors / "config.ini"
    config.write_text("load_priority=second,first\n", encoding="utf-8")
    checker = AscendEnvChecker(str(tmp_path / "plugin.so"))
    checker.ascend_opp_path = str(tmp_path)
    expected = ["custom", str(vendors / "second"), str(vendors / "first")]
    expected.extend(_ascend_custom_op_paths())
    with mock.patch.dict(os.environ, {"ASCEND_CUSTOM_OPP_PATH": "custom"}), \
            mock.patch.object(checker, "_check_env") as check_env, \
            mock.patch.object(checker, "check_deps_version") as check_deps:
        checker.set_env()
        checker.set_env()
        assert os.environ["ASCEND_CUSTOM_OPP_PATH"].split(":") == expected
        config.write_text("load_priority=first,third\n", encoding="utf-8")
        checker.set_env()
        assert os.environ["ASCEND_CUSTOM_OPP_PATH"].split(":") == expected + [str(vendors / "third")]
        assert check_env.call_count == check_deps.call_count == 3
