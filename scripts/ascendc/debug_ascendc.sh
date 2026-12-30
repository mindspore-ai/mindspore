#!/bin/bash
# Copyright 2024 Huawei Technologies Co., Ltd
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

set -e
script_path=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
ms_path=$(realpath "${script_path}/../../")
source "$ms_path/scripts/build/abi.sh"
set_ms_build_path "$ms_path"
echo "The ms project is located in: ${ms_path}"
ascendc_910_path=${ms_path}/mindspore/ops/kernel/ascend/ascendc/custom_ascendc_910
ascendc_910b_path=${ms_path}/mindspore/ops/kernel/ascend/ascendc/custom_ascendc_910b
ascendc_prebuild_path=${ms_path}/mindspore/ops/kernel/ascend/ascendc/prebuild/$(arch)/custom_ascendc_ops
plugin_paths=(
  "$BUILD_PATH/package/build/lib/mindspore/lib/plugin/ascend"
  "$BUILD_PATH/package/mindspore/lib/plugin/ascend"
)
# The source tree can still contain an ABI 0 installation after an ABI 1 build.
if [[ "$ENABLE_GLIBCXX" == "OFF" ]]; then
  plugin_paths+=("$ms_path/mindspore/python/mindspore/lib/plugin/ascend")
fi
echo "Custom ascendc prebuild ops path: ${ascendc_prebuild_path}"
echo "Package path: $BUILD_PATH/package"

copy_ascendc_custom() {
  local path
  for path in "${plugin_paths[@]}"; do
    mkdir -p "$path"
    cp -r "$ascendc_prebuild_path"/. "$path/"
  done
}

delete_ascendc_custom() {
  local path
  echo "Delete custom ascendc cache."
  rm -rf "$ascendc_910_path" "$ascendc_910b_path" "$ascendc_prebuild_path"
  for path in "${plugin_paths[@]}"; do
    rm -rf "$path"/custom_ascendc_*
  done
}

if [[ "$1" != "" ]]; then
  case $1 in
  -c)
    copy_ascendc_custom
    ;;
  -d)
    delete_ascendc_custom
    ;;
  -f)
    delete_ascendc_custom
    bash "$script_path/ascendc_compile.sh"
    copy_ascendc_custom
    ;;
  esac
fi
