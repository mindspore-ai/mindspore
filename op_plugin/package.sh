#!/bin/bash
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

set -euo pipefail

BASEPATH=$(cd "$(dirname "$0")/"; pwd)
OUTPUT_PATH="${BASEPATH}/output"

# Check for Python in virtual environment first
# Support both Unix-style (bin/python) and Windows-style (Scripts/python.exe) paths
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    if [[ -f "${VIRTUAL_ENV}/Scripts/python.exe" ]]; then
        PYTHON="${VIRTUAL_ENV}/Scripts/python.exe"
        echo "Using Python from virtual environment (Windows): $PYTHON"
    elif [[ -f "${VIRTUAL_ENV}/bin/python" ]]; then
        PYTHON="${VIRTUAL_ENV}/bin/python"
        echo "Using Python from virtual environment (Unix): $PYTHON"
    else
        echo "Error: Python executable not found in virtual environment (${VIRTUAL_ENV})"
        exit 1
    fi
elif [[ -n "${CONDA_DEFAULT_ENV:-}" ]]; then
    if [[ -f "${CONDA_PREFIX}/Scripts/python.exe" ]]; then
        PYTHON="${CONDA_PREFIX}/Scripts/python.exe"
        echo "Using Python from conda environment (Windows): $PYTHON"
    elif [[ -f "${CONDA_PREFIX}/bin/python" ]]; then
        PYTHON="${CONDA_PREFIX}/bin/python"
        echo "Using Python from conda environment (Unix): $PYTHON"
    else
        echo "Error: Python executable not found in conda environment (${CONDA_PREFIX})"
        exit 1
    fi
else
    # Fall back to standard detection
    PYTHON="${PYTHON:-}"
    if [[ -z "${PYTHON}" ]]; then
        if command -v python3 >/dev/null 2>&1; then
            PYTHON="python3"
        elif command -v python >/dev/null 2>&1; then
            PYTHON="python"
        else
            echo "Error: python not found in PATH"
            exit 1
        fi
    fi
fi

# Platform detection
get_platform_info() {
    local system
    system=$(uname -s | tr '[:upper:]' '[:lower:]')
    local machine
    machine=$(uname -m | tr '[:upper:]' '[:lower:]')

    if [[ -n "${TARGET_OS:-}" ]]; then
        system=$(echo "${TARGET_OS}" | tr '[:upper:]' '[:lower:]')
    fi
    if [[ -n "${TARGET_ARCH:-}" ]]; then
        machine=$(echo "${TARGET_ARCH}" | tr '[:upper:]' '[:lower:]')
    fi

    case $system in
        linux)
            OS="linux"
            ;;
        darwin)
            OS="darwin"
            ;;
        msys*|cygwin*|mingw*)
            OS="win"
            ;;
        *)
            OS="$system"
            ;;
    esac

    case $machine in
        x86_64|amd64)
            ARCH="x86_64"
            ;;
        aarch64|arm64|armv8l)
            if [[ "$OS" == "linux" ]]; then
                ARCH="aarch64"
            else
                ARCH="arm64"
            fi
            ;;
        *)
            ARCH="$machine"
            ;;
    esac

    echo "$ARCH $OS"
}

# Get Python version and tags
get_python_info() {
    local py_version
    py_version=$("${PYTHON}" --version 2>&1 | cut -d' ' -f2)
    local major
    major=$(echo "${py_version}" | cut -d'.' -f1)
    local minor
    minor=$(echo "${py_version}" | cut -d'.' -f2)

    case $major.$minor in
        3.9)
            PY_TAGS="cp39-cp39"
            ;;
        3.10)
            PY_TAGS="cp310-cp310"
            ;;
        3.11)
            PY_TAGS="cp311-cp311"
            ;;
        3.12)
            PY_TAGS="cp312-cp312"
            ;;
        *)
            echo "Error: Python version $py_version is not supported. Please use Python 3.9-3.12"
            exit 1
            ;;
    esac

    echo "${py_version} ${PY_TAGS}"
}

# Build for specific platform
build_for_platform() {
    local target_arch="$1"
    local target_os="$2"

    echo "Building for platform: ${target_arch}/${target_os}"

    # Set environment variables for cross-compilation
    export TARGET_ARCH="$target_arch"
    export TARGET_OS="$target_os"

    # Clean previous builds
    rm -rf "${BASEPATH}/dist"

    # Build wheel (allow setuptools to stage into build/lib; we'll clean it after)
    "${PYTHON}" setup.py bdist_wheel

    # Cleanup setuptools staging dirs not needed by our layout
    if [ -d "${BASEPATH}/build/lib" ]; then
        rm -rf "${BASEPATH}/build/lib"
    fi
    shopt -s nullglob
    for t in "${BASEPATH}"/build/temp.*; do
        if [ -d "${t}" ]; then
            rm -rf "${t}"
        fi
    done
    shopt -u nullglob
}

# Multi-platform build
build_multi_platform() {
    cat <<'EOF'
Error: multi-platform wheel packaging is disabled.

Reason:
  setup.py packages the already-built native plugin binary from ./build/.
  Reusing one host build across multiple TARGET_OS/TARGET_ARCH values produces
  incorrectly tagged wheels that contain the wrong platform binary.

Action:
  Run native build/package on each supported target platform separately:
    Linux x86_64
    Linux aarch64
    Windows x86_64
    Windows arm64
    macOS arm64
EOF
    exit 1
}

# Single platform build
build_single_platform() {
    local arch
    local os
    read -r arch os < <(get_platform_info)
    local py_version
    local py_tags
    read -r py_version py_tags < <(get_python_info)

    echo "Building for current platform: $arch/$os with Python $py_version"
    build_for_platform "$arch" "$os"

    # Move built wheels to output directory
    if [ -d "${BASEPATH}/dist" ]; then
        mv "${BASEPATH}/dist"/*.whl "${OUTPUT_PATH}/"
    fi
}

# Create output directory
if [ ! -d "${OUTPUT_PATH}" ]; then
    mkdir -pv "${OUTPUT_PATH}"
fi

# Derive a PEP 440-compatible version from a release branch name.
derive_version_from_branch() {
    local branch="${1:-}"

    case "${branch}" in
        r[0-9]*.[0-9]*.[0-9]*)
            echo "${branch#r}"
            ;;
        release_[0-9]*.[0-9]*.[0-9]*)
            echo "${branch#release_}"
            ;;
        release-[0-9]*.[0-9]*.[0-9]*)
            echo "${branch#release-}"
            ;;
        release/[0-9]*.[0-9]*.[0-9]*)
            echo "${branch#release/}"
            ;;
        [0-9]*.[0-9]*.[0-9]*)
            echo "${branch}"
            ;;
        *)
            return 1
            ;;
    esac
}

# Write version file
write_version() {
    if [ ! -e "${BASEPATH}/version.txt" ]; then
        local branch version
        branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null || true)
        if [ -z "${branch}" ] || ! version=$(derive_version_from_branch "${branch}"); then
            echo "Error: Cannot derive package version from branch '${branch:-unknown}'. Please create version.txt explicitly." >&2
            exit 1
        fi
        echo "${version}" > "${BASEPATH}/version.txt"
    fi
}

# Generate checksums
write_checksum() {
    cd "${OUTPUT_PATH}"
    shopt -s nullglob
    local found=false


    # Detect OS for checksum command
    local checksum_cmd
    if [[ "$OSTYPE" == "darwin"* ]]; then
        checksum_cmd="shasum -a 256"
    else
        checksum_cmd="sha256sum -b"
    fi


    for PACKAGE_NAME in ms_op_plugin-*.whl; do
        found=true
        echo "Generating checksum for: ${PACKAGE_NAME}"
        $checksum_cmd "${PACKAGE_NAME}" > "${PACKAGE_NAME}.sha256"
    done
    shopt -u nullglob
    if [ "${found}" = false ]; then
        echo "No wheel files found to generate checksums"
    fi
}

# Main execution
main() {
    local build_type=${1:-single}

    echo "=== MindSpore Op Plugin Build Script ==="
    echo "Build type: $build_type"

    # Write version file
    write_version

    # Change to base directory
    cd "${BASEPATH}"

    # Build based on type
    case $build_type in
        multi|all)
            build_multi_platform
            ;;
        single|current)
            build_single_platform
            ;;
        *)
            echo "Usage: $0 [single|multi]"
            echo "  single: Build for current platform only"
            echo "  multi:  Disabled to avoid generating mis-tagged cross-platform wheels"
            exit 1
            ;;
    esac

    # Generate checksums
    write_checksum

    echo "=== Build completed successfully ==="
    echo "Output directory: ${OUTPUT_PATH}"
    if [ -d "${OUTPUT_PATH}" ]; then
        echo "Generated packages:"
        ls -la "${OUTPUT_PATH}"/*.whl 2>/dev/null || echo "No wheel files found"
    fi
}

# Execute main function with command line arguments
main "$@"
