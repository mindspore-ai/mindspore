"""Exercise the wheel packaging configuration without building native targets."""
from pathlib import Path
import shutil
import subprocess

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
