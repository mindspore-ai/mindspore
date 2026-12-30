/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "ir/generator.h"
#include "ops_utils/dl_utils.h"
#include "ops_utils/op_utils.h"
#include "utils/log_adapter.h"

namespace mindspore::kernel {
namespace {
template <typename Func>
Func ResolvePluginFunction(void *handle, const char *name) {
  return reinterpret_cast<Func>(DL_SYM(handle, name));
}

// The core library does not link libtorch. Install the CPU generator bridge with
// the op plugin's persistent at::CPUGeneratorImpl when the plugin is available.
void InstallPluginCpuGeneratorBridge() {
  void *handle = ops::GetOpPluginHandle();
  if (handle == nullptr) {
    return;
  }
  auto version = ResolvePluginFunction<int (*)()>(handle, "MSOpPluginCpuGeneratorAbiVersion");
  if (version == nullptr || version() < 1) {
    MS_LOG(INFO) << "Op plugin does not provide the CPU generator bridge.";
    return;
  }
  random::CpuGeneratorBridge bridge;
  bridge.abi_version = version();
  bridge.create = ResolvePluginFunction<void *(*)()>(handle, "MSOpPluginCreateCpuGenerator");
  bridge.destroy = ResolvePluginFunction<void (*)(void *)>(handle, "MSOpPluginDestroyCpuGenerator");
  bridge.state_size = ResolvePluginFunction<int (*)(void *)>(handle, "MSOpPluginCpuGeneratorStateSize");
  bridge.get_state = ResolvePluginFunction<int (*)(void *, uint8_t *, int)>(handle, "MSOpPluginGetCpuGeneratorState");
  bridge.set_state =
    ResolvePluginFunction<int (*)(void *, const uint8_t *, int)>(handle, "MSOpPluginSetCpuGeneratorState");
  bridge.manual_seed = ResolvePluginFunction<int (*)(void *, uint64_t)>(handle, "MSOpPluginCpuGeneratorManualSeed");
  bridge.initial_seed = ResolvePluginFunction<int (*)(void *, uint64_t *)>(handle, "MSOpPluginCpuGeneratorInitialSeed");
  bridge.clone = ResolvePluginFunction<void *(*)(void *)>(handle, "MSOpPluginCloneCpuGenerator");
  bridge.next_uint64 = ResolvePluginFunction<int (*)(void *, uint64_t *)>(handle, "MSOpPluginCpuGeneratorNextUint64");
  bridge.last_error = ResolvePluginFunction<const char *(*)()>(handle, "MSOpPluginGetLastError");
  random::InstallCpuGeneratorBridge(bridge);
}

const bool registered = [] {
  random::RegisterCpuGeneratorBridgeInstaller(InstallPluginCpuGeneratorBridge);
  return true;
}();
}  // namespace
}  // namespace mindspore::kernel
