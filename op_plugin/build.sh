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


# Logging helpers
# Provides: log_info, log_warning, log_error, log_success
if [[ -t 1 ]]; then
    COLOR_RESET="\033[0m"
    COLOR_BLUE="\033[34m"
    COLOR_YELLOW="\033[33m"
    COLOR_RED="\033[31m"
    COLOR_GREEN="\033[32m"
else
    COLOR_RESET=""
    COLOR_BLUE=""
    COLOR_YELLOW=""
    COLOR_RED=""
    COLOR_GREEN=""
fi

_log_ts() {
    date '+%Y-%m-%d %H:%M:%S'
}

log_info() {
    echo -e "${COLOR_BLUE}[$(_log_ts)] [INFO] $*${COLOR_RESET}"
}

log_warning() {
    echo -e "${COLOR_YELLOW}[$(_log_ts)] [WARN] $*${COLOR_RESET}"
}

log_error() {
    echo -e "${COLOR_RED}[$(_log_ts)] [ERROR] $*${COLOR_RESET}" 1>&2
}

log_success() {
    echo -e "${COLOR_GREEN}[$(_log_ts)] [OK] $*${COLOR_RESET}"
}


# Global variables
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
OUTPUT_PATH="${SCRIPT_DIR}/output"
LIBTORCH_DIR="${SCRIPT_DIR}/third_party/libtorch"
LIBTORCH_INCLUDE_DIR="${LIBTORCH_DIR}/include"
LIBTORCH_INCLUDE_ARCHIVE="${LIBTORCH_DIR}/include.tar.gz"
LIBTORCH_INCLUDE_MARKER="${LIBTORCH_INCLUDE_DIR}/torch/csrc/api/include/torch/torch.h"
PLATFORM_CONFIG="${SCRIPT_DIR}/platform_config.json"
LIBTORCH_RUNTIME_DIR=""
LIBTORCH_LFS_RUNTIME_PATH=""
LIBTORCH_REQUIRED_RUNTIME_FILES=()
PLATFORM_CONFIG_PYTHON=""

if [[ ! -f "${PLATFORM_CONFIG}" ]]; then
    echo "[ERROR] Platform configuration file not found: ${PLATFORM_CONFIG}" >&2
    exit 1
fi

if command -v python3 >/dev/null 2>&1; then
    PLATFORM_CONFIG_PYTHON="python3"
elif command -v python >/dev/null 2>&1; then
    PLATFORM_CONFIG_PYTHON="python"
else
    echo "[ERROR] Required command not found: python3 or python (needed to parse platform_config.json)" >&2
    exit 1
fi
export PLATFORM_CONFIG_PYTHON

# Dynamically determine thread count based on the machine's CPU cores
if command -v nproc >/dev/null 2>&1; then
    # Linux systems typically have nproc
    THREAD_NUM=$(nproc)
elif command -v sysctl >/dev/null 2>&1; then
    # macOS and some BSD systems have sysctl
    THREAD_NUM=$(sysctl -n hw.ncpu)
else
    # Default fallback to 4 threads if we can't determine the CPU count
    THREAD_NUM=4
fi

# Limit the thread count to a reasonable maximum to avoid overwhelming the system
if [[ $THREAD_NUM -gt 16 ]]; then
    # Use 75% of available cores for builds to leave some headroom
    THREAD_NUM=$((THREAD_NUM * 3 / 4))
    # Ensure it's at least 1
    if [[ $THREAD_NUM -lt 1 ]]; then
        THREAD_NUM=1
    fi
fi

ENABLE_ASAN="off"
CLEAN_BUILD=false
VERBOSE=false
COMPONENT_MODE=false
CUSTOM_PATHS=false
CLEAN_ONLY=false

mk_new_dir() {
    local create_dir="$1"

    # Only create the directory if it doesn't exist
    # This enables incremental builds by not deleting existing content
    if [[ ! -d "${create_dir}" ]]; then
        log_info "Creating directory: ${create_dir}"
        mkdir -pv "${create_dir}"
    else
        log_info "Directory already exists: ${create_dir} (using for incremental build)"
    fi
}

write_checksum() {
    cd "$OUTPUT_PATH" || exit 1

    local package_list
    package_list=$(ls *.whl 2>/dev/null || true)

    if [[ -z "$package_list" ]]; then
        log_warning "No whl packages found for checksum generation"
        return 0
    fi

    # Detect OS for checksum command
    local checksum_cmd
    if [[ "$OSTYPE" == "darwin"* ]]; then
        checksum_cmd="shasum -a 256"
    else
        checksum_cmd="sha256sum -b"
    fi

    for package_name in $package_list; do
        log_info "Generating checksum for: $package_name"
        $checksum_cmd "$package_name" > "$package_name.sha256"
    done
}

check_binary_file() {
    local binary_dir="$1"

    if [[ ! -d "$binary_dir" ]]; then
        log_warning "Binary directory does not exist: $binary_dir"
        return 0
    fi

    for cur_file in "${binary_dir}"/*.o; do
        if [[ -f "$cur_file" ]]; then
            local file_lines
            file_lines=$(wc -l < "$cur_file" 2>/dev/null || echo "0")

            if [[ "$file_lines" -eq 3 ]]; then
                log_warning "$cur_file is not a valid binary file"
                return 1
            fi
        fi
    done
    return 0
}

clean_build() {
    log_info "Cleaning build directories..."

    local dirs_to_clean=("$BUILD_DIR" "$OUTPUT_PATH")
    if [[ "$COMPONENT_MODE" != true ]]; then
        dirs_to_clean+=("$SCRIPT_DIR/dist" "$SCRIPT_DIR/ms_op_plugin.egg-info")
    fi

    for dir in "${dirs_to_clean[@]}"; do
        if [[ -d "$dir" ]]; then
            log_info "Removing: $dir"
            rm -rf "$dir"
        fi
    done

    log_success "Clean completed"
}

usage() {
    cat << EOF
Usage: bash build.sh [OPTIONS]

Build MindSpore Op Plugin

Options:
    -h, --help          Show this help message
    -a, --asan <on|off> Enable/disable ASAN (Address Sanitizer), default: off
    -j, --jobs <num>    Parallel make jobs (defaults to MAX_JOBS or CPU-based detection)
    -c, --clean         Clean build directories before building
    -v, --verbose       Enable verbose output
    --clean-only        Only clean build directories and exit
    --component         Stage the component for MindSpore instead of a separate wheel
    --python <path>     Python interpreter to use for Torch discovery and staging
    --build-dir <path>  Native build directory (component mode)
    --output-dir <path> Component staging directory (component mode)

Examples:
    bash build.sh                    # Build with default settings
    bash build.sh -a on             # Build with ASAN enabled
    bash build.sh -j 16             # Build with 16 parallel jobs
    bash build.sh -c                # Clean and build
    bash build.sh --clean-only      # Only clean build directories

EOF
}

# Check if value is 'on' or 'off'
check_on_off() {
    local value="$1"
    local option_name="$2"

    if [[ "$value" != "on" && "$value" != "off" ]]; then
        log_error "Invalid value '$value' for option $option_name. Use 'on' or 'off'"
        usage
        exit 1
    fi
}

# Check if value is a positive integer
check_positive_int() {
    local value="$1"
    local option_name="$2"

    if ! [[ "$value" =~ ^[1-9][0-9]*$ ]]; then
        log_error "Invalid value '$value' for option $option_name. Must be a positive integer"
        usage
        exit 1
    fi
}

source "${SCRIPT_DIR}/scripts/libtorch_utils.sh"

# Parse command line arguments
parse_args() {
    local jobs="${MAX_JOBS:-}"
    while [[ $# -gt 0 ]]; do
        case $1 in
            -h|--help)
                usage
                exit 0
                ;;
            -a|--asan)
                if [[ -z "${2:-}" ]]; then
                    log_error "Option $1 requires an argument"
                    usage
                    exit 1
                fi
                check_on_off "$2" "$1"
                ENABLE_ASAN="$2"
                shift 2
                ;;
            -j|--jobs)
                if [[ -z "${2:-}" ]]; then
                    log_error "Option $1 requires an argument"
                    usage
                    exit 1
                fi
                jobs="$2"
                shift 2
                ;;
            -c|--clean)
                CLEAN_BUILD=true
                shift
                ;;
            -v|--verbose)
                VERBOSE=true
                shift
                ;;
            --component)
                COMPONENT_MODE=true
                shift
                ;;
            --python|--build-dir|--output-dir)
                if [[ -z "${2:-}" ]]; then
                    log_error "Option $1 requires an argument"
                    exit 1
                fi
                case "$1" in
                    --python) PLATFORM_CONFIG_PYTHON="$2" ;;
                    --build-dir) BUILD_DIR="$2"; CUSTOM_PATHS=true ;;
                    --output-dir) OUTPUT_PATH="$2"; CUSTOM_PATHS=true ;;
                esac
                shift 2
                ;;
            --clean-only)
                CLEAN_ONLY=true
                shift
                ;;
            *)
                log_error "Unknown option: $1"
                usage
                exit 1
                ;;
        esac
    done
    if [[ -n "$jobs" ]]; then
        check_positive_int "$jobs" "--jobs or MAX_JOBS"
        THREAD_NUM="$jobs"
    fi
}


# Build the plugin
build_ms_plugin() {
    log_info "Starting MindSpore Op Plugin build..."
    log_info "Build directory: $BUILD_DIR"
    log_info "Output directory: $OUTPUT_PATH"
    log_info "Threads: $THREAD_NUM"
    log_info "ASAN: $ENABLE_ASAN"

    # Create directories
    mkdir -pv "${BUILD_DIR}"
    mkdir -pv "${OUTPUT_PATH}"

    # Prepare CMake arguments
    local probe_args=()
    if [[ "$COMPONENT_MODE" == true ]]; then
        probe_args+=(--require-cpu)
    fi
    "$PLATFORM_CONFIG_PYTHON" "${SCRIPT_DIR}/tools/build_torch_variant.py" \
        --output "${BUILD_DIR}/torch_build_args.txt" ${probe_args[@]+"${probe_args[@]}"}
    local cmake_args=("-DPython3_EXECUTABLE=$PLATFORM_CONFIG_PYTHON")
    local torch_arg
    while IFS= read -r torch_arg; do
        cmake_args+=("$torch_arg")
    done < "${BUILD_DIR}/torch_build_args.txt"
    if grep -qx -- '-DOP_PLUGIN_TORCH_ROOT=' "${BUILD_DIR}/torch_build_args.txt"; then
        if [[ ! -d "$LIBTORCH_DIR" ]]; then
            log_error "No installed Torch or bundled LibTorch is available; install the configured Torch first"
            exit 1
        fi
        resolve_libtorch_runtime_layout_from_config
        ensure_libtorch_runtime
        ensure_libtorch_headers
    fi

    # On macOS, detect architecture and set CMAKE_OSX_ARCHITECTURES
    if [[ "$OSTYPE" == "darwin"* ]]; then
        cmake_args+=("-DCMAKE_OSX_ARCHITECTURES=arm64")
        log_info "Detected arm64 libtorch 2.7.1, setting CMAKE_OSX_ARCHITECTURES=arm64"
    fi

    if [[ "$ENABLE_ASAN" == "on" ]]; then
        cmake_args+=("-DENABLE_ASAN=ON")
        log_info "Address Sanitizer enabled"
    fi

    if [[ "$VERBOSE" == "true" ]]; then
        cmake_args+=("-DCMAKE_VERBOSE_MAKEFILE=ON")
    fi

    if [[ ${#cmake_args[@]} -gt 0 ]]; then
        log_info "CMake arguments: ${cmake_args[*]}"
    else
        log_info "CMake arguments: (none)"
    fi

    # Build
    cd "$BUILD_DIR" || exit 1

    log_info "Running cmake..."
    if [[ ${#cmake_args[@]} -gt 0 ]]; then
        if ! cmake "${cmake_args[@]}" "$SCRIPT_DIR"; then
            log_error "CMake configuration failed"
            exit 1
        fi
    else
        if ! cmake "$SCRIPT_DIR"; then
            log_error "CMake configuration failed"
            exit 1
        fi
    fi

    log_info "Running make with $THREAD_NUM jobs..."
    if ! make -j"$THREAD_NUM"; then
        log_error "Make build failed"
        exit 1
    fi

    log_success "Build completed successfully"
}

# Verify build artifacts
verify_build() {
    log_info "Verifying build artifacts..."

    cd "$BUILD_DIR" || exit 1

    # Check for the main plugin library (platform-specific extension)
    local plugin_lib=""
    if [[ "$OSTYPE" == "darwin"* ]]; then
        plugin_lib="libms_op_plugin.dylib"
    elif [[ "$OSTYPE" == "msys"* ]] || [[ "$OSTYPE" == "cygwin"* ]] || [[ "$OSTYPE" == "mingw"* ]]; then
        plugin_lib="ms_op_plugin.dll"
    else
        plugin_lib="libms_op_plugin.so"
    fi

    if [[ ! -f "$plugin_lib" ]]; then
        log_error "Plugin library not found: $plugin_lib"
        exit 1
    fi

    log_info "Plugin library found: $plugin_lib"
    log_info "Library size: $(ls -lh "$plugin_lib" | awk '{print $5}')"

    log_success "Build verification passed"
}

# Package the build
package_build() {
    log_info "Packaging build..."

    cd "$OUTPUT_PATH" || exit 1

    # Run package script
    log_info "Running package script..."
    if ! PYTHON="$PLATFORM_CONFIG_PYTHON" bash "${SCRIPT_DIR}/package.sh"; then
        log_error "Packaging failed"
        exit 1
    fi

    # Generate checksums for whl files after packaging
    write_checksum

    log_success "Packaging completed"
}

# Main function
main() {
    log_info "=== MindSpore Op Plugin Build Script ==="

    # Parse arguments
    parse_args "$@"

    if [[ "$CUSTOM_PATHS" == true && "$COMPONENT_MODE" != true ]]; then
        log_error '--build-dir and --output-dir require --component'
        exit 1
    fi

    # Resolve paths before changing directory; preserve a venv Python symlink.
    local selected_python
    selected_python=$(command -v -- "$PLATFORM_CONFIG_PYTHON") || {
        log_error "Python executable not found: $PLATFORM_CONFIG_PYTHON"
        exit 1
    }
    PLATFORM_CONFIG_PYTHON="$(cd "$(dirname "$selected_python")" && pwd)/$(basename "$selected_python")"
    local selected_prefix
    selected_prefix=$("$PLATFORM_CONFIG_PYTHON" -c 'import sys; print(sys.prefix)')
    if [[ -n "${CONDA_PREFIX:-${VIRTUAL_ENV:-}}" && "${CONDA_PREFIX:-${VIRTUAL_ENV:-}}" != "$selected_prefix" ]]; then
        log_error "Activate the selected Python environment before building"
        exit 1
    fi
    BUILD_DIR=$("$PLATFORM_CONFIG_PYTHON" -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).resolve())' "$BUILD_DIR")
    OUTPUT_PATH=$("$PLATFORM_CONFIG_PYTHON" -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).resolve())' "$OUTPUT_PATH")

    # Clean if requested
    if [[ "$CLEAN_BUILD" == "true" || "$CLEAN_ONLY" == "true" ]]; then
        clean_build
        if [[ "$CLEAN_ONLY" == "true" ]]; then
            exit 0
        fi
    fi

    # Build the plugin
    build_ms_plugin

    # Verify build
    verify_build

    # A unified build stages a component rather than a separate distribution.
    if [[ "$COMPONENT_MODE" == true ]]; then
        "$PLATFORM_CONFIG_PYTHON" "$SCRIPT_DIR/setup.py" --stage-component \
            --build-dir "$BUILD_DIR" --output-dir "$OUTPUT_PATH"
    else
        package_build
    fi

    log_success "=== MindSpore Op Plugin build completed successfully ==="
    log_info "Output directory: $OUTPUT_PATH"

    # List generated files
    if [[ -d "$OUTPUT_PATH" ]]; then
        log_info "Generated packages:"
        if [[ "$COMPONENT_MODE" == true ]]; then
            ls -la "$OUTPUT_PATH"
        else
            ls -la "$OUTPUT_PATH"/*.whl 2>/dev/null || log_warning "No wheel files found"
        fi
    fi
}

# Run main function with all arguments
main "$@"
