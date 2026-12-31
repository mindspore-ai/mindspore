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
@pytest.mark.parametrize("legacy_symlink", [False, True])
def test_abi1_archive_path(tmp_path, legacy_symlink):
    """
    Feature: Collect ABI 1 wheels through the standard output path.
    Description: Package twice with a fresh checkout or a symlink from an earlier ABI 1 build.
    Expectation: The wheel and checksum are written directly to the repository's output directory.
    """
    archive = tmp_path / "output"
    isolated = tmp_path / "build/abi1/output"
    if legacy_symlink:
        isolated.mkdir(parents=True)
        (isolated / "old.whl").write_bytes(b"old")
        archive.symlink_to(isolated.relative_to(tmp_path), target_is_directory=True)
    stage = tmp_path / "build/abi1/package"
    (stage / "mindspore").mkdir(parents=True)
    (stage / "mindspore.egg-info").mkdir()
    (stage / "dist").mkdir()
    (tmp_path / "setup.py").touch()

    # Let the top-level CMake logic select the output directory without building native targets.
    config = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    script = tmp_path / "package.cmake"
    script.write_text(config[config.index("set(CPACK_MS_OUTPUT_DIR"):], encoding="utf-8")
    (tmp_path / "cmake").mkdir()
    shutil.copy2(ROOT / "cmake/package_script.cmake", tmp_path / "cmake/package.cmake")
    shutil.copy2(ROOT / "cmake/package_output.cmake", tmp_path / "cmake")

    def package(contents):
        (stage / "dist/mindspore-1.0-py3-none-any.whl").write_bytes(contents)
        subprocess.run(["cmake", "-DCMAKE_SYSTEM_NAME=Linux", "-DCMAKE_HOST_SYSTEM_PROCESSOR=x86_64",
                        f"-DCPACK_CMAKE_SOURCE_DIR={tmp_path}", f"-DCPACK_PACK_ROOT_DIR={stage}",
                        f"-DBUILD_PATH={stage.parent}", "-DMS_CXX11_ABI=1", "-DCPACK_MS_PACKAGE_NAME=mindspore",
                        f"-DCPACK_PYTHON_EXE={sys.executable}", "-DCPACK_PYTHON_VERSION=3.10",
                        "-P", str(script)], cwd=tmp_path, check=True, timeout=30)

    name = "mindspore-1.0-cp310-cp310-linux_x86_64.whl"
    for contents in (b"first", b"second"):
        package(contents)
        assert not archive.is_symlink()
        assert (archive / name).read_bytes() == contents
        assert (archive / (name + ".sha256")).read_text().split() == [hashlib.sha256(contents).hexdigest(), name]

    if legacy_symlink:
        assert (isolated / "old.whl").read_bytes() == b"old"
