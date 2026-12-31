#!/bin/bash
# Copyright 2019-2021 Huawei Technologies Co., Ltd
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
BASEPATH=$(cd "$(dirname $0)"; pwd)
export CUDA_PATH=""

source ./scripts/build/abi.sh
source ./scripts/build/usage.sh
source ./scripts/build/default_options.sh
source ./scripts/build/option_proc_debug.sh
source ./scripts/build/option_proc_mindspore.sh
source ./scripts/build/option_proc_lite.sh
source ./scripts/build/process_options.sh
source ./scripts/build/parse_device.sh
source ./scripts/build/build_mindspore.sh

# check value of input is 'on' or 'off'
# usage: check_on_off arg_value arg_name
check_on_off()
{
  if [[ "X$1" != "Xon" && "X$1" != "Xoff" ]]; then
    echo "Invalid value $1 for option -$2"
    usage
    exit 1
  fi
}

update_submodule()
{
  git submodule update --init metadef
  git submodule update --init dvm
}

build_exit()
{
    echo "$@" >&2
    stty echo
    exit 1
}

make_clean()
{
  echo "enable make clean"
  cd "${BUILD_PATH}/mindspore"
  cmake --build . --target clean
}

echo "---------------- MindSpore: build start ----------------"
init_default_options
process_options "$@"
set_ms_build_path "$BASEPATH"
export BUILD_PATH
if [[ "$ENABLE_GLIBCXX" == "ON" && "$RUN_TESTCASES" == "on" ]]; then
  ut_root="${BASEPATH}/build/mindspore"
  if [[ -f "$ut_root/tests/ut/cpp/ut_INTERNAL_KERNEL_tests" ]] ||
     grep -qsiE '^ENABLE_GLIBCXX:BOOL=(OFF|0)$' "$ut_root/CMakeCache.txt"; then
    echo "ABI 1 unit tests require in-place libraries. Use a separate checkout from the ABI 0 build." >&2
    exit 1
  fi
fi
parse_device

mkdir -pv "${BUILD_PATH}/package/mindspore/lib"
mkdir -pv "${BUILD_PATH}/package/mindspore/lib/plugin"
update_submodule

build_mindspore

if [[ "X$ENABLE_MAKE_CLEAN" = "Xon" ]]; then
  make_clean
fi
source_package="${BASEPATH}/mindspore/python/mindspore"
if [[ "$ENABLE_GLIBCXX" == "ON" && "$(uname -s)" == "Linux" && "$RUN_TESTCASES" != "on" ]]; then
    # Do not mix host libraries with an existing ABI 0 in-place installation.
    echo "ABI 1 package output: ${MS_OUTPUT_DIR} (skipping in-place deployment)"
    if compgen -G "$source_package/*.so" > /dev/null || compgen -G "$source_package/lib/*.so*" > /dev/null; then
        echo "[WARNING] Existing libraries in $source_package were not updated and may use a different ABI." >&2
        echo "Remove ${BASEPATH}/mindspore/python from PYTHONPATH before testing the wheel in ${MS_OUTPUT_DIR}." >&2
    fi
elif [[ "X$ENABLE_ACL" == "Xon" ]] && [[ "X$ENABLE_D" == "Xoff" ]]; then
    echo "acl mode, skipping deploy phase"
    rm -rf -- "${MS_OUTPUT_DIR}/_CPack_Packages"
elif [[ "X$FASTER_BUILD_FOR_PLUGINS" == "Xon" ]]; then
    echo "plugin mode, skipping deploy phase"
    rm -rf -- "${MS_OUTPUT_DIR}/_CPack_Packages"
else
    if [[ "$RUN_TESTCASES" == "on" && "$ENABLE_GLIBCXX" == "ON" ]]; then
        # CI collects C++ tests from the standard test directory and imports Python from the source tree.
        mkdir -p "$ut_root/tests/ut/cpp"
        cp -f "${BUILD_PATH}"/mindspore/tests/ut/cpp/ut_*_tests "$ut_root/tests/ut/cpp/"
        cp -rf "${BUILD_PATH}/mindspore/googletest" "$ut_root/"
    fi
    cp -rf "${BUILD_PATH}/package/mindspore/lib" "$source_package"
    cp -rf "${BUILD_PATH}/package/mindspore/"*.so "$source_package"
fi
echo "---------------- MindSpore: build end   ----------------"
