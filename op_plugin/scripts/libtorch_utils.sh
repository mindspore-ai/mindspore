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

PLATFORM_CONFIG="${PLATFORM_CONFIG:-}"

_platform_config_python() {
    if [[ -n "${PLATFORM_CONFIG_PYTHON:-}" ]] && command -v "${PLATFORM_CONFIG_PYTHON}" >/dev/null 2>&1; then
        echo "${PLATFORM_CONFIG_PYTHON}"
        return 0
    fi

    if command -v python3 >/dev/null 2>&1; then
        echo "python3"
        return 0
    fi

    if command -v python >/dev/null 2>&1; then
        echo "python"
        return 0
    fi

    echo "[ERROR] Platform configuration parser requires python3 or python" >&2
    return 1
}

_config_json_query() {
    local mode="$1"
    local path="$2"
    local python_bin

    if [[ -z "${PLATFORM_CONFIG}" ]] || [[ ! -f "${PLATFORM_CONFIG}" ]]; then
        echo "[ERROR] Platform configuration file not found or not set" >&2
        return 1
    fi

    python_bin=$(_platform_config_python) || return 1

    "${python_bin}" - "${PLATFORM_CONFIG}" "${mode}" "${path}" <<'PY'
import json
import sys
from pathlib import Path

config_path, mode, path = sys.argv[1:4]
data = json.loads(Path(config_path).read_text())

def resolve_path(root, dotted_path):
    cur = root
    if not dotted_path:
        return cur
    for part in dotted_path.split('.'):
        if not part:
            continue
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur

value = resolve_path(data, path)

if mode == "get":
    if value is None:
        sys.exit(1)
    if isinstance(value, (dict, list)):
        print(json.dumps(value, ensure_ascii=False))
    else:
        print(value)
elif mode == "array":
    if not isinstance(value, list):
        sys.exit(1)
    for item in value:
        print(item)
elif mode == "keys":
    if not isinstance(value, dict):
        sys.exit(1)
    for key in sorted(value.keys()):
        print(key)
elif mode == "exists":
    print("1" if value is not None else "0")
else:
    sys.exit(1)
PY
}

_config_json_get() {
    _config_json_query "get" "$1"
}

_config_json_get_array() {
    _config_json_query "array" "$1"
}

_config_json_get_keys() {
    _config_json_query "keys" "$1"
}

_config_json_exists() {
    _config_json_query "exists" "$1"
}

get_platform_key() {
    local os_type arch

    if [[ "$OSTYPE" == "darwin"* ]]; then
        os_type="darwin"
    elif [[ "$OSTYPE" == "linux"* ]] || [[ "$OSTYPE" == "gnu"* ]]; then
        os_type="linux"
    else
        return 1
    fi

    arch=$(uname -m 2>/dev/null || true)
    case "${arch}" in
        x86_64|amd64) arch="x86_64" ;;
        aarch64) arch="aarch64" ;;
        arm64) arch="arm64" ;;
        *) return 1 ;;
    esac

    echo "${os_type}_${arch}"
}

resolve_libtorch_runtime_layout_from_config() {
    local platform_key
    platform_key=$(get_platform_key) || {
        log_error "Unable to determine current platform key"
        exit 1
    }

    local platform_exists
    platform_exists=$(_config_json_exists "platforms.${platform_key}") || {
        log_error "Failed to read platform configuration"
        exit 1
    }

    if [[ "${platform_exists}" != "1" ]]; then
        local supported_platforms
        local -a supported_platform_keys=()
        local supported_platform_key
        while IFS= read -r supported_platform_key; do
            [[ -n "${supported_platform_key}" ]] && supported_platform_keys+=("${supported_platform_key}")
        done < <(_config_json_get_keys "platforms")
        if [[ ${#supported_platform_keys[@]} -gt 0 ]]; then
            supported_platforms=$(IFS=", "; echo "${supported_platform_keys[*]}")
        else
            supported_platforms="(unknown)"
        fi
        log_error "Platform '${platform_key}' is not supported in the configuration"
        log_error "Supported platforms: ${supported_platforms}"
        exit 1
    fi

    LIBTORCH_RUNTIME_DIR="${LIBTORCH_DIR}/$(_config_json_get "platforms.${platform_key}.runtime_dir")"
    LIBTORCH_LFS_RUNTIME_PATH=$(_config_json_get "platforms.${platform_key}.lfs_path")

    LIBTORCH_REQUIRED_RUNTIME_FILES=()
    while IFS= read -r file; do
        [[ -n "${file}" && "${file}" != "null" ]] && LIBTORCH_REQUIRED_RUNTIME_FILES+=("${file}")
    done < <(_config_json_get_array "platforms.${platform_key}.runtime_files")
}

is_lfs_pointer_file() {
    local file_path="$1"
    [[ -f "${file_path}" ]] || return 1
    LC_ALL=C grep -aqm1 '^version https://git-lfs.github.com/spec/v1$' "${file_path}"
}

has_lfs_pointer_files_in_dir() {
    local dir_path="$1"
    local file_path
    [[ -d "${dir_path}" ]] || return 1

    while IFS= read -r -d '' file_path; do
        if is_lfs_pointer_file "${file_path}"; then
            return 0
        fi
    done < <(find "${dir_path}" -type f -print0 2>/dev/null)

    return 1
}

fetch_lfs_objects() {
    local lfs_filter="$1"
    local description="$2"

    if ! command -v git >/dev/null 2>&1; then
        log_error "Required command not found: git"
        exit 1
    fi

    if ! git -C "${SCRIPT_DIR}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        log_error "Automatic fetch for ${description} requires a Git working tree"
        exit 1
    fi

    if ! git -C "${SCRIPT_DIR}" lfs version >/dev/null 2>&1; then
        log_error "Git LFS support is required so the build can fetch ${description} automatically"
        exit 1
    fi

    # A clone created before `git lfs install` may have Git LFS available on the
    # machine but not configured for this repository yet. Bootstrap the local
    # filter/hook setup here so the build can fetch bundled artifacts without
    # requiring a manual pre-step from the user.
    if ! git -C "${SCRIPT_DIR}" lfs install --local >/dev/null 2>&1; then
        log_error "Failed to initialize Git LFS for the current repository"
        exit 1
    fi

    log_info "Fetching ${description} automatically through Git LFS"
    if ! git -C "${SCRIPT_DIR}" lfs pull --include="${lfs_filter}" --exclude=""; then
        log_error "Automatic fetch of ${description} failed"
        exit 1
    fi
}

fetch_libtorch_headers_archive() {
    local lfs_path
    lfs_path=$(_config_json_get "libtorch_headers.lfs_path") || {
        log_error "Failed to read libtorch headers LFS path from configuration"
        exit 1
    }
    fetch_lfs_objects "${lfs_path}" "bundled libtorch headers"
}

fetch_libtorch_runtime_artifacts() {
    fetch_lfs_objects "${LIBTORCH_LFS_RUNTIME_PATH}" "bundled libtorch runtime artifacts"
}

ensure_libtorch_headers() {
    if [[ -f "${LIBTORCH_INCLUDE_MARKER}" ]]; then
        log_info "Bundled libtorch headers already extracted, skipping"
        return 0
    fi

    if [[ ! -f "${LIBTORCH_INCLUDE_ARCHIVE}" ]] || is_lfs_pointer_file "${LIBTORCH_INCLUDE_ARCHIVE}"; then
        fetch_libtorch_headers_archive
    fi

    if [[ ! -f "${LIBTORCH_INCLUDE_ARCHIVE}" ]]; then
        log_error "Bundled libtorch headers are unavailable after the automatic fetch step"
        exit 1
    fi

    if is_lfs_pointer_file "${LIBTORCH_INCLUDE_ARCHIVE}"; then
        log_error "Bundled libtorch headers are still unresolved after the automatic fetch step"
        exit 1
    fi

    if ! command -v tar >/dev/null 2>&1; then
        log_error "Required command not found: tar"
        exit 1
    fi

    log_info "Preparing bundled libtorch headers"
    if ! tar -xzf "${LIBTORCH_INCLUDE_ARCHIVE}" -C "${LIBTORCH_DIR}"; then
        log_error "Failed to prepare bundled libtorch headers"
        exit 1
    fi

    if [[ ! -f "${LIBTORCH_INCLUDE_MARKER}" ]]; then
        log_error "Bundled libtorch headers were prepared, but required header files are still missing"
        exit 1
    fi

    log_success "Bundled libtorch headers are ready"
}

runtime_files_ready() {
    local runtime_file
    for runtime_file in "${LIBTORCH_REQUIRED_RUNTIME_FILES[@]}"; do
        if [[ ! -f "${LIBTORCH_RUNTIME_DIR}/${runtime_file}" ]]; then
            return 1
        fi
    done
    return 0
}

ensure_libtorch_runtime() {
    if [[ -z "${LIBTORCH_RUNTIME_DIR}" ]]; then
        resolve_libtorch_runtime_layout_from_config
    fi

    if [[ ! -d "${LIBTORCH_RUNTIME_DIR}" ]] || has_lfs_pointer_files_in_dir "${LIBTORCH_RUNTIME_DIR}" || ! runtime_files_ready; then
        fetch_libtorch_runtime_artifacts
    fi

    if [[ ! -d "${LIBTORCH_RUNTIME_DIR}" ]]; then
        log_error "Bundled libtorch runtime artifacts are unavailable after the automatic fetch step"
        exit 1
    fi

    if has_lfs_pointer_files_in_dir "${LIBTORCH_RUNTIME_DIR}"; then
        log_error "Bundled libtorch runtime artifacts are still unresolved after the automatic fetch step"
        exit 1
    fi

    if ! runtime_files_ready; then
        log_error "Bundled libtorch runtime artifacts are still incomplete after the automatic fetch step"
        exit 1
    fi

    log_success "Bundled libtorch runtime artifacts are ready"
}
