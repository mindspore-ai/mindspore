"""Exercise the wheel packaging configuration without building native targets."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.skipif(not shutil.which("cmake") or not shutil.which("cpack"), reason="Requires CMake and CPack")
@pytest.mark.parametrize("config", ["package.cmake", "package_mac.cmake", "package_win.cmake"])
def test_repeated_packaging_keeps_source_tree_clean(tmp_path, config):
    """
    Feature: External CPack generator for MindSpore wheels.
    Description: Run CPack twice with an existing mindspore source directory.
    Expectation: The staged files stay in the build tree and no nested source directory appears.
    """
    # Use the platform's CPack configuration with a single file in place of the native targets.
    settings, include, _ = (ROOT / "cmake" / config).read_text(encoding="utf-8").partition("include(CPack)")
    assert include
    (tmp_path / "cmake").mkdir()
    (tmp_path / "cmake/package_script.cmake").touch()
    build = tmp_path / "build/mindspore"
    for directory in (tmp_path, build):
        (directory / "mindspore").mkdir(parents=True)
    (tmp_path / "CMakeLists.txt").write_text(
        'cmake_minimum_required(VERSION 3.14)\n'
        'project(MindSpore NONE)\n'
        'set(BUILD_PATH "${CMAKE_SOURCE_DIR}/build")\n'
        f'{settings}{include}\n'
        'install(FILES CMakeLists.txt DESTINATION .)\n', encoding="utf-8")
    subprocess.run(["cmake", "-S", ".", "-B", str(build)], cwd=tmp_path, check=True, timeout=30)
    for directory in (tmp_path, build):
        subprocess.run(["cpack", "--config", str(build / "CPackConfig.cmake")], cwd=directory, check=True, timeout=30)
        assert (tmp_path / "build/package/mindspore/CMakeLists.txt").is_file()
        assert (build / "mindspore.json").is_file()
        assert not (tmp_path / "mindspore/mindspore").exists()
        assert not (build / "mindspore/mindspore").exists()


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("cmake"), reason="Requires Linux and CMake")
@pytest.mark.parametrize("precreate_output", [False, True])
def test_abi1_archive_path(tmp_path, precreate_output):
    """
    Feature: Collect ABI 1 wheels through the standard output path.
    Description: Package twice, then switch to ABI 0 and back in the same checkout.
    Expectation: The archive sees the current ABI 1 wheel and checksum without overwriting an ABI 0 build.
    """
    archive = tmp_path / "output"
    isolated = tmp_path / "build/abi1/output"
    if precreate_output:
        archive.mkdir()
    stage = tmp_path / "package"
    (stage / "mindspore").mkdir(parents=True)
    (stage / "mindspore.egg-info").mkdir()
    (stage / "dist").mkdir()
    (tmp_path / "setup.py").touch()

    def package(destination, contents):
        (stage / "dist/mindspore-1.0-py3-none-any.whl").write_bytes(contents)
        subprocess.run(["cmake", "-DCMAKE_SYSTEM_NAME=Linux", "-DCMAKE_HOST_SYSTEM_PROCESSOR=x86_64",
                        f"-DCPACK_CMAKE_SOURCE_DIR={tmp_path}", f"-DCPACK_PACK_ROOT_DIR={stage}",
                        f"-DCPACK_MS_OUTPUT_DIR={destination}", "-DCPACK_MS_PACKAGE_NAME=mindspore",
                        f"-DCPACK_PYTHON_EXE={sys.executable}", "-DCPACK_PYTHON_VERSION=3.10",
                        "-P", str(ROOT / "cmake/package_script.cmake")], cwd=tmp_path, check=True, timeout=30)

    name = "mindspore-1.0-cp310-cp310-linux_x86_64.whl"
    for contents in (b"first", b"second"):
        package(isolated, contents)
        assert (archive / name).samefile(isolated / name)
        assert (archive / name).read_bytes() == contents
        assert (archive / (name + ".sha256")).read_text().split() == [hashlib.sha256(contents).hexdigest(), name]

    package(archive, b"abi0")
    assert (isolated / name).read_bytes() == b"second"
    package(isolated, b"abi1")
    assert (archive / name).read_bytes() == b"abi0"
    assert (isolated / name).read_bytes() == b"abi1"
