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
"""Subprocess setup for the in-tree MSAdapter API tests."""

import importlib.util
import os
from pathlib import Path

import pytest


@pytest.fixture
def msadapter_subprocess_env(monkeypatch, tmp_path):
    """Select the copied frontend for child Python processes of MSA tests."""
    package_root = Path(__file__).resolve().parents[3] / "mindspore/python/mindspore"
    if not (package_root / "msadapter/__init__.py").is_file():
        package_root = Path(importlib.util.find_spec("mindspore").origin).parent
    assert (package_root / "msa_thirdparty/torch/__init__.py").is_file(), \
        f"The installed MindSpore package does not contain the MSA frontend: {package_root}"
    # Expose only compatibility packages, not MindSpore's stdlib-named modules.
    frontend_path = tmp_path / "frontend"
    frontend_path.mkdir()
    for package in ("msadapter", "msa_thirdparty"):
        (frontend_path / package).symlink_to(package_root / package, target_is_directory=True)
    paths = [str(package_root / "msa_thirdparty"), str(frontend_path)]
    paths.extend(filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep)))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(dict.fromkeys(paths)))
