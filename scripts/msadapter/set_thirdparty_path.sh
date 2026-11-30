#!/bin/bash
# Copyright 2026 Huawei Technologies Co., Ltd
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
# ============================================================================

# Usage: source set_thirdparty_path.sh [mindspore_package_directory]
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "Source this script to update the current shell's PYTHONPATH." >&2
    exit 1
fi

_msadapter_set_thirdparty_path() {
    if (( $# > 1 )); then
        echo "Usage: source set_thirdparty_path.sh [mindspore_package_directory]" >&2
        return 1
    fi

    local msa_package_root
    if (( $# == 1 )); then
        msa_package_root="$1"
    else
        local msa_script_dir
        msa_script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)" || return 1
        msa_package_root="${msa_script_dir}/../../mindspore/python/mindspore"
    fi

    if [[ ! -d "${msa_package_root}/msadapter" || ! -d "${msa_package_root}/msa_thirdparty" ]]; then
        echo "Expected a MindSpore package directory containing msadapter and msa_thirdparty: ${msa_package_root}" >&2
        return 1
    fi
    msa_package_root="$(cd -- "${msa_package_root}" && pwd -P)" || return 1

    local msa_path_prefix="${msa_package_root}:${msa_package_root}/msa_thirdparty"
    case "${PYTHONPATH-}" in
        "${msa_path_prefix}"|"${msa_path_prefix}":*) ;;
        *) PYTHONPATH="${msa_path_prefix}${PYTHONPATH:+:${PYTHONPATH}}" ;;
    esac
    export PYTHONPATH
}

if _msadapter_set_thirdparty_path "$@"; then
    unset -f _msadapter_set_thirdparty_path
else
    unset -f _msadapter_set_thirdparty_path
    return 1
fi
