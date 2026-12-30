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

# Select the same staging tree for native builds and tools run outside build.sh.
set_ms_build_path()
{
  local default_glibcxx=OFF
  if [[ "$(uname -s)" == "Linux" ]]; then
    default_glibcxx=ON
  fi
  case "${ENABLE_GLIBCXX:-$default_glibcxx}" in
    ON|on|1)
      ENABLE_GLIBCXX=ON
      BUILD_PATH="$1/build/abi1"
      ;;
    OFF|off|0)
      ENABLE_GLIBCXX=OFF
      BUILD_PATH="$1/build"
      ;;
    *)
      echo "ENABLE_GLIBCXX must be ON, OFF, 1 or 0" >&2
      return 1
      ;;
  esac
}
