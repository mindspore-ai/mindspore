#!/usr/bin/env python3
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
"""Smoke-verify a macOS ms_op_plugin wheel installation."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
_PLATFORM_CONFIG_PATH = _PROJECT_ROOT / "platform_config.json"
_PLATFORM_CONFIG = json.loads(_PLATFORM_CONFIG_PATH.read_text(encoding="utf-8"))

_DARWIN_PLUGIN_DYLIB = "libms_op_plugin.dylib"


def _get_macos_runtime_dylibs() -> tuple[str, ...]:
    """Derive macOS codesign dylib list from platform_config.json."""
    config = _PLATFORM_CONFIG
    darwin = config["platforms"]["darwin_arm64"]
    return (*darwin["runtime_files"], _DARWIN_PLUGIN_DYLIB)


MACOS_RUNTIME_DYLIBS = _get_macos_runtime_dylibs()


def _run(
    cmd: list[str],
    *,
    check: bool = True,
    capture_output: bool = False,
    text: bool = True,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    """Execute a subprocess command with optional logging."""
    print("+", " ".join(str(part) for part in cmd))
    return subprocess.run(cmd, check=check, capture_output=capture_output, text=text, cwd=cwd, env=env)


def build_isolated_env() -> dict[str, str]:
    """Return an environment that does not leak repo-local Python import paths."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    return env


def build_smoke_test_program() -> str:
    """Return the inline smoke-test program run inside the temp venv."""
    return textwrap.dedent(
        """
        import mindspore as ms
        import ms_op_plugin
        from mindspore import Tensor, mint
        import numpy as np

        print("before context", flush=True)
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target='CPU')
        print("before tensor", flush=True)
        x = Tensor(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        print("before sin", flush=True)
        y = mint.sin(x)
        print("after sin", y, flush=True)
        """
    ).strip()


def get_venv_python(venv_dir: Path) -> Path:
    """Return the python executable path inside a virtual environment."""
    if os_name() == "darwin" or os_name() == "linux":
        return venv_dir / "bin" / "python"
    return venv_dir / "Scripts" / "python.exe"


def os_name() -> str:
    return platform.system().lower()


def create_virtualenv(base_python: str, venv_dir: Path, *, system_site_packages: bool) -> Path:
    """Create a temporary virtual environment for wheel install validation."""
    cmd = [base_python, "-m", "venv"]
    if system_site_packages:
        cmd.append("--system-site-packages")
    cmd.append(str(venv_dir))
    _run(cmd)
    return get_venv_python(venv_dir)


def install_wheel(venv_python: Path, wheel_path: Path) -> None:
    """Install the target wheel into the temp virtual environment."""
    _run([str(venv_python), "-m", "pip", "install", "--force-reinstall", str(wheel_path)])


def get_installed_package_lib_dir(venv_python: Path, *, cwd: Path) -> Path:
    """Resolve the installed ms_op_plugin/lib directory inside the temp venv."""
    result = _run(
        [
            str(venv_python),
            "-I",
            "-c",
            "import pathlib, ms_op_plugin; print(pathlib.Path(ms_op_plugin.__file__).resolve().parent / 'lib')",
        ],
        capture_output=True,
        cwd=cwd,
        env=build_isolated_env(),
    )
    return Path(result.stdout.strip())


def verify_installed_runtime_artifacts(lib_dir: Path) -> None:
    """Verify codesign validity for all packaged macOS runtime dylibs."""
    for dylib_name in MACOS_RUNTIME_DYLIBS:
        dylib_path = lib_dir / dylib_name
        if not dylib_path.exists():
            raise FileNotFoundError(f"Missing installed runtime dylib: {dylib_path}")
        subprocess.run(
            ["/usr/bin/codesign", "--verify", "--verbose=2", str(dylib_path)],
            check=True,
            text=True,
        )


def run_smoke_test(venv_python: Path, *, cwd: Path) -> None:
    """Run the plugin-backed mint.sin smoke test in a fresh process."""
    _run(
        [str(venv_python), "-I", "-c", build_smoke_test_program()],
        cwd=cwd,
        env=build_isolated_env(),
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for wheel verification."""
    parser = argparse.ArgumentParser(description="Verify a macOS ms_op_plugin wheel install.")
    parser.add_argument("wheel", type=Path, help="Path to the ms_op_plugin wheel to validate.")
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Base Python interpreter used to create the temp venv. Default: current interpreter.",
    )
    parser.add_argument(
        "--venv-dir",
        type=Path,
        default=None,
        help="Optional explicit virtualenv directory. Default: auto-created temp dir.",
    )
    parser.add_argument(
        "--no-system-site-packages",
        action="store_true",
        help="Do not reuse host site-packages. Use this only if the venv can install MindSpore dependencies itself.",
    )
    parser.add_argument(
        "--keep-venv",
        action="store_true",
        help="Keep the created virtualenv directory after verification.",
    )
    return parser.parse_args()


def _validate_host() -> None:
    if os_name() != "darwin":
        raise RuntimeError("This verification script is intended for macOS.")
    if platform.machine().lower() not in {"arm64", "aarch64"}:
        raise RuntimeError("This verification script requires macOS arm64.")
    if not shutil.which("codesign"):
        raise RuntimeError("codesign is required on macOS but was not found.")


def main() -> int:
    args = parse_args()
    _validate_host()

    wheel_path = args.wheel.resolve()
    if not wheel_path.exists():
        raise FileNotFoundError(f"Wheel not found: {wheel_path}")

    cleanup = False
    if args.venv_dir is not None:
        venv_dir = args.venv_dir.resolve()
    else:
        venv_dir = Path(tempfile.mkdtemp(prefix="ms_op_plugin_wheel_verify_"))
        cleanup = not args.keep_venv

    try:
        venv_python = create_virtualenv(
            args.python,
            venv_dir,
            system_site_packages=not args.no_system_site_packages,
        )
        install_wheel(venv_python, wheel_path)
        import_cwd = venv_dir / "import_check"
        import_cwd.mkdir(exist_ok=True)
        lib_dir = get_installed_package_lib_dir(venv_python, cwd=import_cwd)
        print(f"Installed runtime lib dir: {lib_dir}")
        verify_installed_runtime_artifacts(lib_dir)
        run_smoke_test(venv_python, cwd=import_cwd)
        print("Wheel install verification passed.")
        return 0
    finally:
        if cleanup:
            shutil.rmtree(venv_dir, ignore_errors=True)
        else:
            print(f"Retained virtualenv: {venv_dir}")


if __name__ == "__main__":
    raise SystemExit(main())
