# Copyright 2025 Huawei Technologies Co., Ltd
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
"""MindSpore custom operator plugin setup configuration."""

import argparse
import hashlib
import importlib.metadata
import os
import re
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import setup, find_packages, Distribution
from setuptools.command.build_py import build_py

try:
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # pragma: no cover
    _bdist_wheel = None


pwd = os.path.dirname(os.path.realpath(__file__))


def _read_file(filename):
    with open(os.path.join(pwd, filename), encoding='UTF-8') as f:
        return f.read()


version = _read_file('version.txt').replace("\n", "")

def _load_platform_config():
    config_path = Path(pwd) / 'platform_config.json'
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)


_PLATFORM_CONFIG = _load_platform_config()

_EXPECTED_TORCH_VERSION = _PLATFORM_CONFIG.get('libtorch_version', '2.7.1')


def _build_runtime_library_names(config):
    runtime_names = {}
    for _, platform_info in config['platforms'].items():
        key = (platform_info['arch'], platform_info['os'])
        runtime_names[key] = tuple(platform_info['runtime_files'])
    return runtime_names


def _build_wheel_platform_tags(config):
    tags = {}
    for _, platform_info in config['platforms'].items():
        if 'wheel_tag' in platform_info:
            key = (platform_info['arch'], platform_info['os'])
            tags[key] = platform_info['wheel_tag']
    return tags


_RUNTIME_LIBRARY_NAMES = _build_runtime_library_names(_PLATFORM_CONFIG)
_WHEEL_PLATFORM_TAGS = _build_wheel_platform_tags(_PLATFORM_CONFIG)

_EXPECTED_TORCH_VERSION_PLACEHOLDER = "__EXPECTED_TORCH_VERSION_FROM_CONFIG__"

_PACKAGE_INIT_CONTENT = '''"""MindSpore Op Plugin Package.

This package performs a lightweight runtime check to ensure that the
installed PyTorch (``torch``) version is compatible with the bundled
``libtorch``. A version mismatch raises RuntimeError before path configuration.
"""

_EXPECTED_TORCH_VERSION = "__EXPECTED_TORCH_VERSION_FROM_CONFIG__"
__version__ = "__PLUGIN_PACKAGE_VERSION__"


def _get_installed_torch_version():
    \"\"\"Get installed torch version without importing torch.

    Returns:
        A version string like '2.7.1' or '2.7.1+cpu', or None if torch is not
        installed (or the version cannot be obtained).
    \"\"\"
    try:
        from importlib import metadata as importlib_metadata
    except ImportError:
        return None

    try:
        return importlib_metadata.version("torch")
    except importlib_metadata.PackageNotFoundError:
        return None
    except (ValueError, TypeError, OSError):
        return None


def _check_torch_version_conflict():
    \"\"\"Detect conflicts between bundled libtorch and user-installed PyTorch.

    The op plugin is built and linked against the recorded libtorch version.
    If the Python-level
    ``torch`` package in the user's environment has a different version,
    there is a high risk that the dynamic loader will pick incompatible
    symbols from multiple libtorch instances, which can lead to random
    crashes or silent correctness issues.

    This function runs on package import:

    - If ``torch`` is not installed, the check is skipped (no conflict).
    - If the installed torch version cannot be obtained, the check is skipped.
    - If the base version (without ``+cuXXX`` suffix) differs from the
      expected version, RuntimeError is raised.
    \"\"\"
    raw_version = _get_installed_torch_version()
    if not raw_version:
        return

    # Strip build suffixes such as '+cu121', keeping only x.y.z
    base_version = raw_version.split("+", 1)[0].strip()

    if base_version != _EXPECTED_TORCH_VERSION:
        raise RuntimeError(
            f"ms_op_plugin was built with Torch {_EXPECTED_TORCH_VERSION}, "
            f"but installed Torch is {raw_version}. "
            f"Please install a plugin built with Torch {base_version}, "
            "or rebuild ms_op_plugin in the current environment."
        )


_check_torch_version_conflict()


def _ensure_ms_op_plugin_path():
    \"\"\"Ensure MS_OP_PLUGIN_PATH is configured for current process.

    MindSpore uses the environment variable ``MS_OP_PLUGIN_PATH`` to locate
    the plugin shared library. This repo's docs expect it to be set to the
    *full file path* of the library:

    - Linux: ``.../ms_op_plugin/lib/libms_op_plugin.so``
    - Windows: ``.../ms_op_plugin/lib/ms_op_plugin.dll``

    This function sets/extends the variable for the current Python process
    at import time to improve out-of-the-box usability.
    \"\"\"
    import os
    import sys
    from pathlib import Path

    pkg_dir = Path(__file__).resolve().parent
    lib_dir = pkg_dir / "lib"
    if sys.platform.startswith("win"):
        lib_name = "ms_op_plugin.dll"
    elif sys.platform == "darwin":
        lib_name = "libms_op_plugin.dylib"
    else:
        lib_name = "libms_op_plugin.so"
    lib_path = str((lib_dir / lib_name).resolve())

    current = os.environ.get("MS_OP_PLUGIN_PATH", "")
    if not current:
        os.environ["MS_OP_PLUGIN_PATH"] = lib_path
        return

    if not os.path.isfile(current):
        print(
            f"Warning: MS_OP_PLUGIN_PATH points to a non-existent file: {current}. "
            f"Overriding with: {lib_path}"
        )
        os.environ["MS_OP_PLUGIN_PATH"] = lib_path
        return

    print(
        "Info: MS_OP_PLUGIN_PATH is already set. Using the existing value "
        f"without modification: {current}"
    )
    return


_ensure_ms_op_plugin_path()
'''




class BinaryDistribution(Distribution):
    """Mark the package as platform-specific for wheel generation."""

    def has_ext_modules(self):
        return True


class CleanPackageBuild(build_py):
    """Do not retain an old variant when setuptools reuses its output folder."""

    def run(self):
        target = Path(self.build_lib) / 'ms_op_plugin'
        source = Path(pwd) / 'build' / 'ms_op_plugin'
        if (target.resolve() == source.resolve() or target.is_symlink()
                or (Path(pwd) / 'build').resolve() not in target.resolve().parents):
            raise RuntimeError('Unsafe setuptools package output directory')
        if target.exists():
            shutil.rmtree(target)
        super().run()


if _bdist_wheel is not None:
    class BinaryWheel(_bdist_wheel):
        """Generate a non-pure, platform-tagged wheel."""

        def finalize_options(self):
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self):
            python_tag, abi_tag, _ = super().get_tag()
            return python_tag, abi_tag, get_wheel_platform_tag()
else:  # pragma: no cover
    BinaryWheel = None  # pylint: disable=invalid-name


def _get_installed_package_version(package_name):
    """Get installed package version without importing the package itself.

    This function reads version metadata from the installed distribution, which
    avoids importing heavy packages like PyTorch during installation/build.
    """
    try:
        # pylint: disable=import-outside-toplevel
        from importlib import metadata as importlib_metadata
        # pylint: enable=import-outside-toplevel
    except ImportError:
        return None

    try:
        return importlib_metadata.version(package_name)
    except importlib_metadata.PackageNotFoundError:
        return None
    except (ValueError, TypeError, OSError):
        return None


def _warn_torch_version_conflict_during_install():
    """Warn about potential libtorch conflicts during installation/build.

    This is a best-effort check. In some build environments (e.g., isolated
    wheel builds), ``torch`` may not be available, and the check will be
    skipped.
    """
    raw_version = _get_installed_package_version("torch")
    if not raw_version:
        return

    base_version = raw_version.split("+", 1)[0].strip()
    expected_version = _torch_build_config()[1]
    if base_version != expected_version:
        print(
            "Warning: ms_op_plugin detected a potential PyTorch/libtorch "
            "version conflict during installation. "
            f"Installed PyTorch is '{raw_version}', while the plugin bundles "
            f"and links against libtorch '{expected_version}'. "
            "Mixing them may lead to .so/.dll conflicts and undefined "
            "behavior."
        )


def get_platform_info():
    """Get platform information for cross-platform support."""
    target_os = os.environ.get('TARGET_OS')
    target_arch = os.environ.get('TARGET_ARCH')

    system = (target_os or platform.system()).lower()
    machine = (target_arch or platform.machine()).lower()

    os_map = {
        'linux': 'linux',
        'darwin': 'darwin',
        'windows': 'win',
        'win': 'win',
    }
    os_name = os_map.get(system, system)

    x86_aliases = {'x86_64', 'amd64'}
    arm_aliases = {'aarch64', 'arm64', 'armv8l'}

    if machine in x86_aliases:
        arch = 'x86_64'
    elif machine in arm_aliases:
        arch = 'aarch64' if os_name == 'linux' else 'arm64'
    else:
        arch = machine

    return arch, os_name


def _torch_build_config():
    """Read the Torch source selected by the existing CMake build."""
    cache = Path(pwd) / 'build' / 'CMakeCache.txt'
    values = {}
    if cache.exists():
        for line in cache.read_text(encoding='utf-8').splitlines():
            if line.startswith('OP_PLUGIN_TORCH_') and '=' in line:
                key, value = line.split('=', 1)
                values[key.split(':', 1)[0]] = value
    return values.get('OP_PLUGIN_TORCH_ROOT', ''), values.get('OP_PLUGIN_TORCH_VERSION', _EXPECTED_TORCH_VERSION)


def runtime_library_path(runtime, name):
    """Locate a runtime library in Torch or its adjacent dependency packages."""
    runtime = Path(runtime)
    local = runtime / name
    if local.is_file():
        return local
    package_root = runtime.parent.parent
    adjacent = package_root / 'torch.libs' / name
    if adjacent.is_file():
        return adjacent
    for library_dir in ('lib', 'lib64'):
        for library in sorted((package_root / 'nvidia').glob('*/' + library_dir + '/' + name)):
            if library.is_file():
                return library
    return adjacent


def installed_runtime_files(runtime):
    """Collect CPU libraries and their Torch, auditwheel and NVIDIA dependencies."""
    runtime = Path(runtime)
    pending = ['libc10.so', 'libtorch_cpu.so']
    result = set()
    while pending:
        name = pending.pop()
        if name in result:
            continue
        library = runtime_library_path(runtime, name)
        if not library.is_file():
            raise RuntimeError('Missing Torch runtime library: ' + str(library))
        result.add(name)
        dynamic = subprocess.check_output(['readelf', '-d', str(library)], text=True)
        for dependency in re.findall(r'\(NEEDED\).*\[([^\]]+)\]', dynamic):
            if runtime_library_path(runtime, dependency).is_file():
                pending.append(dependency)
            elif re.match(r'lib(?:cu(?:da|pti|blas|dnn|fft|rand|solver|sparse)|nv|nccl)', dependency):
                raise RuntimeError('Missing Torch runtime dependency: ' + dependency)
    return sorted(result)


def get_torch_lib_path():
    """Get PyTorch library path based on platform."""
    arch, os_name = get_platform_info()
    torch_root, _ = _torch_build_config()
    if torch_root:
        return str(Path(torch_root) / 'lib'), os_name

    supported_platforms = {}
    for _, platform_info in _PLATFORM_CONFIG['platforms'].items():
        key = (platform_info['arch'], platform_info['os'])
        supported_platforms[key] = platform_info['runtime_dir']

    platform_key = (arch, os_name)
    if platform_key not in supported_platforms:
        raise ValueError(f"Unsupported platform {arch}/{os_name}")

    torch_lib = os.path.join(
        'third_party', 'libtorch',
        supported_platforms[platform_key]
    )

    return torch_lib, os_name


def get_runtime_library_names():
    """Return the trimmed set of runtime libraries for the active target."""
    platform_key = get_platform_info()
    torch_root, _ = _torch_build_config()
    if torch_root:
        runtime = Path(torch_root) / 'lib'
        if platform_key[1] == 'linux':
            return installed_runtime_files(runtime)
        pattern = '*.dll' if platform_key[1] == 'win' else '*.dylib'
        return sorted(path.name for path in runtime.glob(pattern))
    if platform_key not in _RUNTIME_LIBRARY_NAMES:
        raise ValueError(f"Unsupported platform {platform_key[0]}/{platform_key[1]}")
    return _RUNTIME_LIBRARY_NAMES[platform_key]


_MACOS_PLUGIN_DYLIB = 'libms_op_plugin.dylib'


def get_macos_codesign_dylib_names():
    """Return macOS runtime dylibs plus the plugin library for codesigning."""
    runtime = get_runtime_library_names()
    return (*runtime, _MACOS_PLUGIN_DYLIB)


def get_wheel_platform_tag():
    """Return a pip-compatible wheel platform tag for the active target."""
    platform_key = get_platform_info()
    if platform_key not in _WHEEL_PLATFORM_TAGS:
        raise ValueError(f"Unsupported platform {platform_key[0]}/{platform_key[1]}")
    if platform_key[1] == 'linux' and _torch_build_config()[0]:
        return 'linux_' + platform_key[0]
    return _WHEEL_PLATFORM_TAGS[platform_key]


def _create_build_dirs():
    """Create build/ms_op_plugin and build/ms_op_plugin/lib directories."""
    build_root = Path('build')
    build_root.mkdir(exist_ok=True)

    ms_op_plugin_dir = build_root / 'ms_op_plugin'
    if ms_op_plugin_dir.is_symlink():
        raise RuntimeError('Generated package directory must not be a symlink')
    if ms_op_plugin_dir.exists():
        shutil.rmtree(ms_op_plugin_dir)
    ms_op_plugin_dir.mkdir(exist_ok=True)

    lib_dir = ms_op_plugin_dir / 'lib'
    lib_dir.mkdir(exist_ok=True)
    return ms_op_plugin_dir, lib_dir


def _copy_main_plugin_library(lib_dir):
    """Copy the main plugin library into the package lib directory."""
    build_so_path = Path('build/libms_op_plugin.so')
    build_dylib_path = Path('build/libms_op_plugin.dylib')
    build_dll_path = Path('build/ms_op_plugin.dll')
    build_dll_alt = Path('build/Release/ms_op_plugin.dll')

    if build_so_path.exists():
        shutil.copy2(build_so_path, lib_dir / 'libms_op_plugin.so')
        print(f"Copied {build_so_path} to {lib_dir / 'libms_op_plugin.so'}")
        return

    if build_dylib_path.exists():
        shutil.copy2(build_dylib_path, lib_dir / 'libms_op_plugin.dylib')
        print(f"Copied {build_dylib_path} to {lib_dir / 'libms_op_plugin.dylib'}")
        return

    if build_dll_path.exists():
        shutil.copy2(build_dll_path, lib_dir / 'ms_op_plugin.dll')
        print(f"Copied {build_dll_path} to {lib_dir / 'ms_op_plugin.dll'}")
        return

    if build_dll_alt.exists():
        shutil.copy2(build_dll_alt, lib_dir / 'ms_op_plugin.dll')
        print(f"Copied {build_dll_alt} to {lib_dir / 'ms_op_plugin.dll'}")
        return

    raise FileNotFoundError(
        "Main plugin library was not found under build/. "
        "Build the native plugin before packaging."
    )


def _copy_torch_runtime_libs(lib_dir):
    """Copy runtime libs from bundled libtorch into the package lib dir."""
    torch_lib, _ = get_torch_lib_path()
    torch_lib_path = Path(torch_lib)
    if not torch_lib_path.exists():
        raise FileNotFoundError(
            f"Bundled PyTorch runtime directory does not exist: {torch_lib_path}"
        )

    copied_count = 0
    for file_name in get_runtime_library_names():
        lib_file = runtime_library_path(torch_lib_path, file_name)
        if not lib_file.exists():
            raise FileNotFoundError(f"Missing bundled runtime library: {lib_file}")
        shutil.copy2(lib_file, lib_dir / lib_file.name)
        copied_count += 1

    print(f"Copied {copied_count} runtime libs from {torch_lib_path}")


def _codesign_macos_runtime_libs(lib_dir):
    """Re-sign final macOS runtime artifacts after packaging copies complete."""
    if get_platform_info()[1] != 'darwin':
        return

    codesign = shutil.which('codesign') or '/usr/bin/codesign'
    dylib_names = get_macos_codesign_dylib_names()

    for dylib_name in dylib_names:
        dylib_path = lib_dir / dylib_name
        if not dylib_path.exists():
            raise FileNotFoundError(f"Missing macOS runtime library for codesign: {dylib_path}")

        subprocess.run(
            [codesign, '--force', '--sign', '-', str(dylib_path)],
            check=True,
        )
        subprocess.run(
            [codesign, '--verify', '--verbose=2', str(dylib_path)],
            check=True,
        )


def _write_package_init(ms_op_plugin_dir):
    """Write ms_op_plugin/__init__.py with runtime checks."""
    init_file = ms_op_plugin_dir / '__init__.py'
    content = _PACKAGE_INIT_CONTENT.replace(_EXPECTED_TORCH_VERSION_PLACEHOLDER, _torch_build_config()[1])
    content = content.replace('__PLUGIN_PACKAGE_VERSION__', version)
    init_file.write_text(content)
    commit_file = Path(pwd) / 'build' / '.commit_id'
    commit_id = commit_file.read_text(encoding='utf-8').strip() if commit_file.is_file() else 'unknown'
    (ms_op_plugin_dir / '.commit_id').write_text((commit_id or 'unknown') + '\n', encoding='utf-8')


def _write_lib_init(lib_dir):
    """Ensure ms_op_plugin/lib is treated as a Python package."""
    lib_init_file = lib_dir / '__init__.py'
    if lib_init_file.exists():
        return

    lib_init_file.write_text('"""Library files for MindSpore Op Plugin."""\n')


def create_package_structure():
    """Create package structure under build/."""
    ms_op_plugin_dir, lib_dir = _create_build_dirs()
    _copy_main_plugin_library(lib_dir)
    _copy_torch_runtime_libs(lib_dir)
    _codesign_macos_runtime_libs(lib_dir)
    _write_package_init(ms_op_plugin_dir)
    _write_lib_init(lib_dir)


def get_package_config():
    """Get package configuration based on platform."""
    torch_lib, os_name = get_torch_lib_path()

    # Create package structure
    create_package_structure()

    if os_name == 'win':
        package_data = {
            'ms_op_plugin': ['lib/*.dll'],
        }
    elif os_name == 'darwin':
        package_data = {
            'ms_op_plugin': ['lib/*.dylib'],
        }
    else:
        package_data = {
            'ms_op_plugin': ['lib/*.so*'],
        }

    package_data['ms_op_plugin'].append('.commit_id')
    return package_data, torch_lib


def main():
    """Main setup function."""
    _warn_torch_version_conflict_during_install()
    package_data, torch_lib = get_package_config()

    print(f"Building for platform: {get_platform_info()}")
    print(f"PyTorch library path: {torch_lib}")

    setup(
        name='ms_op_plugin',
        version=version,
        author='The MindSpore op_plugin Authors',
        author_email='contact@mindspore.cn',
        download_url='https://gitcode.com/mindspore/mindspore_op_plugin/tags',
        project_urls={
            'Sources': 'https://gitcode.com/mindspore/mindspore_op_plugin',
            'Issue Tracker': (
                'https://gitcode.com/mindspore/mindspore_op_plugin/issues'
            ),
        },
        description="An op_plugin for MindSpore",
        long_description=_read_file('README.md'),
        long_description_content_type='text/markdown',
        license='Apache 2.0',
        packages=find_packages(where='build'),
        package_dir={'': 'build'},
        package_data=package_data,
        include_package_data=True,
        distclass=BinaryDistribution,
        cmdclass={'build_py': CleanPackageBuild, **({'bdist_wheel': BinaryWheel} if BinaryWheel is not None else {})},
        classifiers=[
            'Development Status :: 4 - Beta',
            'Intended Audience :: Developers',
            'License :: OSI Approved :: Apache Software License',
            'Operating System :: OS Independent',
            'Programming Language :: Python :: 3.9',
            'Programming Language :: Python :: 3.10',
            'Programming Language :: Python :: 3.11',
            'Topic :: Scientific/Engineering :: Artificial Intelligence',
        ],
        python_requires='>=3.9',
    )


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def stage_component(build_dir, output_dir):
    """Stage a unified-wheel component using the existing Torch dependency collector."""
    if sys.platform != 'linux' or platform.machine().lower() not in ('aarch64', 'x86_64'):
        raise RuntimeError('The unified component requires Linux x86_64 or aarch64')
    cache = Path(build_dir) / 'CMakeCache.txt'
    values = {}
    for line in cache.read_text(encoding='utf-8').splitlines():
        if line.startswith('OP_PLUGIN_') and '=' in line:
            key, value = line.split('=', 1)
            values[key.split(':', 1)[0]] = value
    torch_root = Path(values['OP_PLUGIN_TORCH_ROOT'])
    if not values['OP_PLUGIN_TORCH_ROOT']:
        raise RuntimeError('The unified component requires an installed CPU Torch')
    torch_dist = importlib.metadata.distribution('torch')
    torch_version = torch_dist.version
    if torch_version.split('+', 1)[0] != values['OP_PLUGIN_TORCH_VERSION']:
        raise RuntimeError('Selected Torch changed after configuring the plugin')
    abi = int(values['OP_PLUGIN_CXX11_ABI'])
    if abi not in (0, 1):
        raise RuntimeError('Invalid Torch C++ ABI in the plugin build')
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(build_dir) / 'libms_op_plugin.so', output / 'libms_op_plugin.so')
    runtime = torch_root / 'lib'
    libraries = installed_runtime_files(runtime)
    for name in libraries:
        shutil.copy2(runtime_library_path(runtime, name), output / name, follow_symlinks=True)
    shutil.copy2(Path(pwd) / 'LICENSE', output / 'LICENSE')
    license_files = [item for item in (torch_dist.files or ()) if '.dist-info/licenses/' in str(item)]
    if not license_files:
        raise RuntimeError('The selected Torch distribution has no license files')
    for item in license_files:
        relative = str(item).split('.dist-info/licenses/', 1)[1]
        destination = output / 'torch_licenses' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(torch_dist.locate_file(item), destination)
    manifest = {'version': version, 'source_commit': 'c9f5ecc29dc496fa403b15ac2d249c5cfaa31e92',
                'torch_version': torch_version, 'cxx11_abi': abi, 'architecture': platform.machine().lower(),
                'libraries': {name: _sha256(output / name) for name in libraries}}
    (output / 'component.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    env = dict(os.environ)
    env.pop('LD_LIBRARY_PATH', None)
    result = subprocess.run(['ldd', str(output / 'libms_op_plugin.so')], env=env,
                            text=True, capture_output=True, check=True)
    if 'not found' in result.stdout:
        raise RuntimeError('Unresolved plugin dependencies:\n' + result.stdout)


if __name__ == '__main__':
    if '--stage-component' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description='Stage the unified MindSpore operator plugin')
        parser.add_argument('--stage-component', action='store_true')
        parser.add_argument('--build-dir', required=True, type=Path)
        parser.add_argument('--output-dir', required=True, type=Path)
        options = parser.parse_args()
        stage_component(options.build_dir, options.output_dir)
    else:
        main()
