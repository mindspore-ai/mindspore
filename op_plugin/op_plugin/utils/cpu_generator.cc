/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "utils/cpu_generator.h"

#include <torch/extension.h>

#include <cstring>
#include <exception>
#include <string>

namespace op_plugin {
namespace {
// Handles are heap-owned at::Generator instances. The framework creates one per
// MindSpore CPU Generator and destroys it when the Generator is released.
thread_local std::string g_last_error;

void SetError(const std::string &message) { g_last_error = message; }

at::Generator *ResolveGenerator(void *handle) {
  if (handle == nullptr) {
    SetError("CPU Generator handle must not be null");
    return nullptr;
  }
  return static_cast<at::Generator *>(handle);
}

template <typename Func>
int RunGuarded(Func &&body) {
  g_last_error.clear();
  try {
    return body();
  } catch (const std::exception &error) {
    SetError(error.what());
  } catch (...) {
    SetError("Unknown failure in the op_plugin CPU Generator");
  }
  return -1;
}
}  // namespace
}  // namespace op_plugin

using op_plugin::ResolveGenerator;
using op_plugin::RunGuarded;
using op_plugin::SetError;

extern "C" int MSOpPluginCpuGeneratorAbiVersion() { return 1; }

extern "C" void *MSOpPluginCreateCpuGenerator() {
  void *result = nullptr;
  (void)RunGuarded([&]() -> int {
    result = static_cast<void *>(new at::Generator(at::make_generator<at::CPUGeneratorImpl>()));
    return 0;
  });
  return result;
}

extern "C" void MSOpPluginDestroyCpuGenerator(void *handle) { delete static_cast<at::Generator *>(handle); }

extern "C" int MSOpPluginCpuGeneratorStateSize(void *handle) {
  int size = -1;
  (void)RunGuarded([&]() -> int {
    auto *gen = ResolveGenerator(handle);
    if (gen == nullptr) return -1;
    auto state = gen->get_state();
    if (!state.defined()) {
      SetError("CPU Generator has no state");
      return -1;
    }
    size = static_cast<int>(state.numel());
    return 0;
  });
  return size;
}

extern "C" int MSOpPluginGetCpuGeneratorState(void *handle, uint8_t *buffer, int buffer_size) {
  return RunGuarded([&]() -> int {
    auto *gen = ResolveGenerator(handle);
    if (gen == nullptr) return -1;
    auto state = gen->get_state().contiguous();
    if (!state.defined()) {
      SetError("CPU Generator has no state");
      return -1;
    }
    const auto expected = state.numel();
    if (buffer == nullptr || buffer_size < expected) {
      SetError("CPU Generator state buffer is smaller than " + std::to_string(expected) + " bytes");
      return -1;
    }
    std::memcpy(buffer, state.data_ptr(), static_cast<size_t>(expected));
    return 0;
  });
}

extern "C" int MSOpPluginSetCpuGeneratorState(void *handle, const uint8_t *buffer, int size) {
  return RunGuarded([&]() -> int {
    auto *gen = ResolveGenerator(handle);
    if (gen == nullptr) return -1;
    if (buffer == nullptr || size < 0) {
      SetError("CPU Generator state must not be null");
      return -1;
    }
    auto state = at::from_blob(const_cast<uint8_t *>(buffer), {static_cast<int64_t>(size)},
                               at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    gen->set_state(state);
    return 0;
  });
}

extern "C" int MSOpPluginCpuGeneratorManualSeed(void *handle, uint64_t seed) {
  return RunGuarded([&]() -> int {
    auto *gen = ResolveGenerator(handle);
    if (gen == nullptr) return -1;
    gen->set_current_seed(seed);
    return 0;
  });
}

extern "C" int MSOpPluginCpuGeneratorInitialSeed(void *handle, uint64_t *seed_out) {
  return RunGuarded([&]() -> int {
    auto *gen = ResolveGenerator(handle);
    if (gen == nullptr) return -1;
    if (seed_out == nullptr) {
      SetError("CPU Generator seed output must not be null");
      return -1;
    }
    *seed_out = gen->current_seed();
    return 0;
  });
}

extern "C" int MSOpPluginCpuGeneratorNextUint64(void *handle, uint64_t *value_out) {
  return RunGuarded([&]() -> int {
    auto *gen = ResolveGenerator(handle);
    if (gen == nullptr) return -1;
    if (value_out == nullptr) {
      SetError("CPU Generator value output must not be null");
      return -1;
    }
    *value_out = gen->get<at::CPUGeneratorImpl>()->random64();
    return 0;
  });
}

extern "C" void *MSOpPluginCloneCpuGenerator(void *handle) {
  void *result = nullptr;
  (void)RunGuarded([&]() -> int {
    auto *gen = ResolveGenerator(handle);
    if (gen == nullptr) return -1;
    result = static_cast<void *>(new at::Generator(gen->clone()));
    return 0;
  });
  return result;
}

extern "C" const char *MSOpPluginGetLastError() { return op_plugin::g_last_error.c_str(); }
