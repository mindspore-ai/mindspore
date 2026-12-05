# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Check the public frontend import after installing a MindSpore wheel."""
import json
from pathlib import Path
import subprocess
import sys

from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1.0)
def test_installed_msadapter_import(tmp_path):
    """
    Feature: Installed MSAdapter frontend.
    Description: Import msadapter outside the checkout in a fresh isolated Python process.
    Expectation: The frontend belongs to the installed MindSpore distribution and multiprocessing
                 resolves to the Python standard library without source paths or startup hooks.
    """
    code = """
from importlib import metadata
from pathlib import Path
import json
import multiprocessing
import sysconfig
import msadapter

distribution = metadata.distribution('mindspore')
expected = Path(distribution.locate_file('msadapter/__init__.py')).resolve()
stdlib = Path(sysconfig.get_path('stdlib')).resolve()
print(json.dumps({
    'recorded': 'msadapter/__init__.py' in {str(item) for item in distribution.files or ()},
    'frontend': str(Path(msadapter.__file__).resolve()), 'expected': str(expected),
    'multiprocessing': str(Path(multiprocessing.__file__).resolve()), 'stdlib': str(stdlib),
}))
"""
    result = subprocess.run([sys.executable, '-I', '-c', code], cwd=tmp_path,
                            capture_output=True, text=True, check=False, timeout=120)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.splitlines()[-1])
    assert report['recorded'], 'The MindSpore wheel does not own the frontend'
    assert report['frontend'] == report['expected'], report
    multiprocessing_path = Path(report['multiprocessing'])
    assert multiprocessing_path.is_relative_to(Path(report['stdlib'])), report
    assert 'mindspore' not in multiprocessing_path.parts, report
