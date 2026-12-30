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
"""Exercise ABI-specific staging with both build trees in the same checkout."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[4]
DEBUG_SCRIPT = 'scripts/ascendc/debug_ascendc.sh'
pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='Linux libstdc++ builds only')


@pytest.fixture(name='checkout')
def checkout_fixture(tmp_path, monkeypatch):
    """Copy the actual scripts, but keep submodules and native compilation out of these tests."""
    shutil.copy2(ROOT / 'build.sh', tmp_path)
    for name in ('build', 'ascendc'):
        shutil.copytree(ROOT / 'scripts' / name, tmp_path / 'scripts' / name)
    for tool in ('git', 'cmake'):
        stub = tmp_path / tool
        stub.write_text('#!/bin/bash\nexit 0\n')
        stub.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    monkeypatch.delenv('ENABLE_GLIBCXX', raising=False)
    monkeypatch.delenv('BUILD_PATH', raising=False)
    return tmp_path


def test_abi_switch_warns_about_in_place_libraries(checkout, monkeypatch):
    """An ABI 1 wheel must not silently leave developers testing the old ABI 0 libraries."""
    source = checkout / 'mindspore/python/mindspore'
    source.mkdir(parents=True)
    for tree in ('build', 'build/abi1'):
        package = checkout / tree / 'package/mindspore'
        (package / 'lib').mkdir(parents=True)
        (package / '_c_expression.so').write_text(tree)
        (package / 'lib/libmindspore.so').write_text(tree)

    def build():
        return subprocess.run(['bash', 'build.sh'], cwd=checkout, check=True, capture_output=True,
                              text=True, timeout=15)

    assert 'PYTHONPATH' not in build().stderr
    monkeypatch.setenv('ENABLE_GLIBCXX', 'OFF')
    build()
    monkeypatch.delenv('ENABLE_GLIBCXX')
    result = build()
    assert '-DENABLE_GLIBCXX=ON' in result.stdout
    assert str(source) in result.stderr and 'PYTHONPATH' in result.stderr
    assert (source / '_c_expression.so').read_text() == 'build'
    assert (source / 'lib/libmindspore.so').read_text() == 'build'


@pytest.mark.parametrize('abi', [None, '0'])
def test_debug_ascendc_uses_selected_tree(checkout, monkeypatch, abi):
    """Copy and clean only the selected package, leaving ABI 0 source plugins alone on ABI 1."""
    if abi is not None:
        monkeypatch.setenv('ENABLE_GLIBCXX', abi)
    prebuild = checkout / 'mindspore/ops/kernel/ascend/ascendc/prebuild' / platform.machine() / 'custom_ascendc_ops'
    prebuild.mkdir(parents=True)
    name = Path('custom_ascendc_910b/kernel')
    (prebuild / name).parent.mkdir()
    (prebuild / name).write_text('new')
    plugins = {checkout / 'mindspore/python/mindspore/lib/plugin/ascend' / name: '0'}
    for tree, value in [('build', '0'), ('build/abi1', '1')]:
        for subdir in ('mindspore', 'build/lib/mindspore'):
            plugins[checkout / tree / 'package' / subdir / 'lib/plugin/ascend' / name] = value
    for path in plugins:
        path.parent.mkdir(parents=True)
        path.write_text('old')

    for option in ('-c', '-d'):
        subprocess.run(['bash', DEBUG_SCRIPT, option], cwd=checkout, check=True, timeout=15)
        for path, value in plugins.items():
            if value != (abi or '1'):
                assert path.read_text() == 'old'
            elif option == '-c':
                assert path.read_text() == 'new'
            else:
                assert not path.exists()


def test_debug_ascendc_rejects_invalid_abi_before_cleaning(checkout, monkeypatch):
    """A typo in the ABI option must not select either tree for deletion."""
    marker = checkout / 'build/package/mindspore/lib/plugin/ascend/custom_ascendc_910b'
    marker.mkdir(parents=True)
    monkeypatch.setenv('ENABLE_GLIBCXX', 'invalid')
    result = subprocess.run(['bash', DEBUG_SCRIPT, '-d'], cwd=checkout, check=False, timeout=15)
    assert result.returncode != 0
    assert marker.is_dir()


def test_debug_ascendc_copies_rebuilt_ops(checkout):
    """The compiler and the debug script must agree on the location of newly built kernels."""
    sources = checkout / 'mindspore/ops/kernel/ascend/ascendc/all_finite'
    for name in ('op_host', 'op_kernel'):
        (sources / name).mkdir(parents=True)
    compiler = checkout / 'mindspore/python/mindspore/custom_compiler'
    compiler.mkdir(parents=True)
    (compiler / 'setup.py').write_text(
        "from pathlib import Path\n"
        "Path('custom_ascendc_910b').mkdir()\n"
        "Path('custom_ascendc_910b/kernel').touch()\n")
    subprocess.run(['bash', DEBUG_SCRIPT, '-f'], cwd=checkout, check=True, timeout=15)
    for subdir in ('mindspore', 'build/lib/mindspore'):
        plugin = checkout / 'build/abi1/package' / subdir / 'lib/plugin/ascend'
        assert (plugin / 'custom_ascendc_910b/kernel').is_file()
