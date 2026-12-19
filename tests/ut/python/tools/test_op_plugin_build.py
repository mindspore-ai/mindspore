"""Exercise the integrated modes of the upstream plugin build entry point."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(name="plugin_build")
def plugin_build_fixture(tmp_path):
    """Prepare an isolated plugin source tree and stub the native build tools."""
    source = tmp_path / 'plugin source'
    (source / 'scripts').mkdir(parents=True)
    (source / 'tools').mkdir()
    binary = tmp_path / 'bin'
    binary.mkdir()
    shutil.copy2(ROOT / 'op_plugin/build.sh', source / 'build.sh')
    (source / 'platform_config.json').write_text('{}')
    (source / 'scripts/libtorch_utils.sh').write_text('')
    (source / 'tools/build_torch_variant.py').write_text('''
import os, pathlib, sys
with open(os.environ['TRACE'], 'a') as out:
    out.write('probe ' + ' '.join(sys.argv[1:]) + '\\n')
if os.environ.get('PROBE_FAIL'):
    sys.exit(23)
if os.environ.get('EMPTY_TORCH'):
    pathlib.Path(sys.argv[sys.argv.index('--output') + 1]).write_text('-DOP_PLUGIN_TORCH_ROOT=\\n')
    sys.exit(0)
pathlib.Path(sys.argv[sys.argv.index('--output') + 1]).write_text(
    '-DOP_PLUGIN_TORCH_ROOT=/selected/torch\\n-DOP_PLUGIN_TORCH_VERSION=2.13.0\\n-DOP_PLUGIN_CXX11_ABI=1\\n')
''')
    (source / 'setup.py').write_text('''
import os, pathlib, sys
with open(os.environ['TRACE'], 'a') as out:
    out.write('stage ' + ' '.join(sys.argv[1:]) + '\\n')
assert '--stage-component' in sys.argv
pathlib.Path(sys.argv[sys.argv.index('--output-dir') + 1], 'component.json').write_text('{}')
''')
    (source / 'package.sh').write_text('''#!/bin/bash
printf 'standalone package\\n' >> "$TRACE"
printf wheel > plugin.whl
''')
    for name, contents in {
            'cmake': '#!/bin/bash\nprintf "cmake %s\\n" "$*" >> "$TRACE"\n',
            'make': '#!/bin/bash\nprintf "make %s\\n" "$*" >> "$TRACE"\nprintf native > libms_op_plugin.so\n'}.items():
        path = binary / name
        path.write_text(contents)
        path.chmod(0o755)
    env = dict(os.environ, PATH=str(binary) + os.pathsep + os.environ['PATH'], TRACE=str(tmp_path / 'trace'))
    env.pop('VIRTUAL_ENV', None)
    env.pop('CONDA_PREFIX', None)
    return source, tmp_path, env


def test_component_build_reuses_upstream_entrypoint_and_selected_python(plugin_build):
    """
    Feature: CPU operator plugin component build entry point.
    Description: Build a component with a selected Python interpreter, custom directories and job count.
    Expectation: The original native build stages the component using the selected CPU Torch and Python.
    """
    source, tmp, env = plugin_build
    env['MAX_JOBS'] = '8'
    build, output = tmp / 'build folder', tmp / 'component folder'
    result = subprocess.run(['bash', str(source / 'build.sh'), '--component', '--python', sys.executable,
                             '--build-dir', str(build), '--output-dir', str(output), '--jobs', '3'],
                            cwd=tmp, env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    trace = (tmp / 'trace').read_text()
    assert '--require-cpu' in trace
    assert f'-DPython3_EXECUTABLE={sys.executable}' in trace
    assert '-DOP_PLUGIN_TORCH_ROOT=/selected/torch' in trace
    assert 'make -j3' in trace and '--stage-component' in trace
    assert 'standalone package' not in trace
    assert (output / 'component.json').is_file()


def test_standalone_build_still_calls_original_package_entrypoint(plugin_build):
    """
    Feature: Standalone CPU operator plugin packaging.
    Description: Run the original build entry point without component mode.
    Expectation: The standalone packaging script creates a wheel without requiring a CPU-only Torch build.
    """
    source, tmp, env = plugin_build
    env['MAX_JOBS'] = '5'
    result = subprocess.run(['bash', str(source / 'build.sh'), '--python', sys.executable],
                            cwd=tmp, env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    trace = (tmp / 'trace').read_text()
    assert '--require-cpu' not in trace and 'standalone package' in trace
    assert 'make -j5\n' in trace
    assert (source / 'output/plugin.whl').is_file()


def test_component_build_stops_when_torch_probe_fails(plugin_build):
    """
    Feature: CPU operator plugin build failure propagation.
    Description: Fail the Torch probe while building a component.
    Expectation: The build returns the probe's exit code before native compilation or component staging.
    """
    source, tmp, env = plugin_build
    env['PROBE_FAIL'] = '1'
    result = subprocess.run(['bash', str(source / 'build.sh'), '--component', '--python', sys.executable,
                             '--build-dir', str(tmp / 'build'), '--output-dir', str(tmp / 'output')],
                            cwd=tmp, env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 23
    trace = (tmp / 'trace').read_text()
    assert '--require-cpu' in trace and 'make ' not in trace and 'stage ' not in trace


def test_component_clean_does_not_remove_callers_dist(plugin_build):
    """
    Feature: CPU operator plugin component cleanup.
    Description: Build a component with cleanup enabled from a directory containing unrelated dist files.
    Expectation: The build succeeds and preserves files in the caller's dist directory.
    """
    source, tmp, env = plugin_build
    keep = tmp / 'dist/keep.txt'
    keep.parent.mkdir()
    keep.write_text('unrelated data')
    result = subprocess.run(['bash', str(source / 'build.sh'), '--component', '--clean', '--python', sys.executable,
                             '--build-dir', str(tmp / 'build'), '--output-dir', str(tmp / 'output')],
                            cwd=tmp, env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert keep.read_text() == 'unrelated data'


def test_standalone_rejects_component_only_build_paths(plugin_build):
    """
    Feature: CPU operator plugin build argument validation.
    Description: Pass a custom build directory without enabling component mode.
    Expectation: The command fails with a component-mode requirement before probing Torch or building.
    """
    source, tmp, env = plugin_build
    result = subprocess.run(['bash', str(source / 'build.sh'), '--build-dir', str(tmp / 'other')],
                            cwd=tmp, env=env, capture_output=True, text=True, check=False)
    assert result.returncode != 0 and 'require --component' in result.stderr
    assert not (tmp / 'trace').exists()


def test_standalone_without_torch_does_not_fetch_unimported_lfs(plugin_build):
    """
    Feature: Standalone CPU operator plugin Torch dependency validation.
    Description: Run a standalone build when the Torch probe returns no installed Torch.
    Expectation: The build requests Torch installation and stops before compilation or packaging.
    """
    source, tmp, env = plugin_build
    env['EMPTY_TORCH'] = '1'
    result = subprocess.run(['bash', str(source / 'build.sh'), '--python', sys.executable],
                            cwd=tmp, env=env, capture_output=True, text=True, check=False)
    assert result.returncode != 0 and 'install the configured Torch first' in result.stderr
    trace = (tmp / 'trace').read_text()
    assert 'make ' not in trace and 'standalone package' not in trace
