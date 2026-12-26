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
"""Check MSAdapter packaging with and without the optional frontend."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

import pytest


@pytest.mark.parametrize("with_adapter", [False, True])
def test_msadapter_wheel(tmp_path, with_adapter):
    """
    Feature: Optional MSAdapter wheel contents.
    Description: Run setup.py against the two CMake staging layouts.
    Expectation: Only builds that stage the frontend include both import paths and their resources.
    """
    root = Path(__file__).resolve().parents[4]
    for name in ("setup.py", "version.txt", "README.md"):
        shutil.copyfile(root / name, tmp_path / name)
    # setup.py writes version information into the source tree as well as the staged package.
    (tmp_path / "mindspore/python/mindspore").mkdir(parents=True)
    stage = tmp_path / "build/package"
    package = stage / "mindspore"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    if with_adapter:
        adapter = package / "msadapter"
        (adapter / "nn").mkdir(parents=True)
        (adapter / "__init__.py").touch()
        (adapter / "nn/__init__.py").touch()
        (adapter / "LICENSE").write_text("resource", encoding="utf-8")

    env = dict(os.environ, BUILD_PATH=str(tmp_path / "build"), COMMIT_ID="test", MS_PACKAGE_NAME="mindspore")
    subprocess.run([sys.executable, str(tmp_path / "setup.py"), "bdist_wheel"], cwd=stage, env=env, check=True)
    wheel, = (stage / "dist").glob("*.whl")
    with ZipFile(wheel) as archive:
        files = set(archive.namelist())
        assert "mindspore/__init__.py" in files
        for prefix in ("msadapter/", "mindspore/msadapter/"):
            if with_adapter:
                assert prefix + "__init__.py" in files
                assert prefix + "nn/__init__.py" in files
                assert archive.read(prefix + "LICENSE") == b"resource"
            else:
                assert not any(name.startswith(prefix) for name in files)
