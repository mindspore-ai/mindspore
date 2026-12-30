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

#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <utility>

#include "ir/generator.h"

namespace mindspore::random {
namespace {
constexpr int32_t kCpuGeneratorBridgeAbiVersion = 1;

bool BridgeComplete(const CpuGeneratorBridge &bridge) {
  return bridge.abi_version >= kCpuGeneratorBridgeAbiVersion && bridge.create != nullptr &&
         bridge.state_size != nullptr && bridge.get_state != nullptr && bridge.set_state != nullptr &&
         bridge.manual_seed != nullptr && bridge.initial_seed != nullptr && bridge.clone != nullptr &&
         bridge.next_uint64 != nullptr;
}

std::mutex &BridgeMutex() {
  static std::mutex mutex;
  return mutex;
}

CpuGeneratorBridge &BridgeStorage() {
  static CpuGeneratorBridge bridge;
  return bridge;
}

bool &BridgeInstalled() {
  static bool installed = false;
  return installed;
}

std::function<void()> &BridgeInstaller() {
  static std::function<void()> installer;
  return installer;
}

std::string BridgeError(const CpuGeneratorBridge &bridge, const char *fallback) {
  if (bridge.last_error != nullptr) {
    const char *message = bridge.last_error();
    if (message != nullptr && message[0] != '\0') {
      return message;
    }
  }
  return fallback;
}

// A CPU Generator whose state lives in the op plugin's at::CPUGeneratorImpl (libtorch).
// The core library does not link libtorch; every state operation goes through the bridge.
class PluginCpuGeneratorImpl final : public GeneratorImpl {
 public:
  PluginCpuGeneratorImpl(const CpuGeneratorBridge &bridge, int32_t index, void *handle)
      : GeneratorImpl("CPU", index), bridge_(bridge), handle_(handle) {}
  ~PluginCpuGeneratorImpl() override {
    if (bridge_.destroy != nullptr && handle_ != nullptr) {
      bridge_.destroy(handle_);
    }
  }
  void ManualSeed(uint64_t seed) override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (bridge_.manual_seed(handle_, seed) != 0) {
      MS_EXCEPTION(RuntimeError) << "Failed to seed the CPU Generator: " << Error("unknown error");
    }
  }
  uint64_t InitialSeed() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    uint64_t seed = 0;
    if (bridge_.initial_seed(handle_, &seed) != 0) {
      MS_EXCEPTION(RuntimeError) << "Failed to query the CPU Generator seed: " << Error("unknown error");
    }
    return seed;
  }
  tensor::TensorPtr GetState() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    const int size = bridge_.state_size(handle_);
    if (size <= 0) {
      MS_EXCEPTION(RuntimeError) << "Failed to query the CPU Generator state size: " << Error("unknown error");
    }
    auto state = std::make_shared<tensor::Tensor>(kNumberTypeUInt8, ShapeVector{size});
    if (bridge_.get_state(handle_, static_cast<uint8_t *>(state->data_c()), size) != 0) {
      MS_EXCEPTION(RuntimeError) << "Failed to read the CPU Generator state: " << Error("unknown error");
    }
    return state;
  }
  void SetState(const tensor::TensorPtr &state) override {
    MS_EXCEPTION_IF_NULL(state);
    if (state->data_type() != kNumberTypeUInt8) {
      MS_EXCEPTION(ValueError) << "CPU Generator state must be a uint8 tensor.";
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const auto bytes = static_cast<int>(state->DataNBytes());
    if (bridge_.set_state(handle_, static_cast<const uint8_t *>(state->data_c()), bytes) != 0) {
      MS_EXCEPTION(RuntimeError) << "Failed to restore the CPU Generator state: " << Error("unknown error");
    }
  }
  std::shared_ptr<GeneratorImpl> Clone() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    void *copy = bridge_.clone(handle_);
    if (copy == nullptr) {
      MS_EXCEPTION(RuntimeError) << "Failed to clone the CPU Generator: " << Error("unknown error");
    }
    return std::make_shared<PluginCpuGeneratorImpl>(bridge_, device_id_, copy);
  }
  // Legacy seed/offset consumers (e.g. the VM RandpermExt fallback) cannot read
  // an MT19937 snapshot as a pair, so derive the pair from the stream itself:
  // each step consumes one draw, which keeps repeated calls distinct and replays
  // when the state is restored.
  std::pair<uint64_t, uint64_t> LegacyStep(uint64_t) {
    std::lock_guard<std::mutex> lock(mutex_);
    uint64_t value = 0;
    if (bridge_.next_uint64(handle_, &value) != 0) {
      MS_EXCEPTION(RuntimeError) << "Failed to draw from the CPU Generator: " << Error("unknown error");
    }
    return {value, 0};
  }
  void *plugin_handle() const { return handle_; }

 private:
  std::string Error(const char *fallback) const { return BridgeError(bridge_, fallback); }

  CpuGeneratorBridge bridge_;
  void *handle_;
};

const CpuGeneratorBridge *EnsureCpuGeneratorBridge() {
  std::function<void()> installer;
  {
    std::lock_guard<std::mutex> lock(BridgeMutex());
    if (BridgeInstalled()) {
      return &BridgeStorage();
    }
    installer = BridgeInstaller();
  }
  if (installer == nullptr) {
    return nullptr;
  }
  // The op plugin may be loaded after the CPU Generator was first requested (the
  // adapter loads it on import), so the install attempt is not cached.
  installer();
  std::lock_guard<std::mutex> lock(BridgeMutex());
  return BridgeInstalled() ? &BridgeStorage() : nullptr;
}

const bool cpu_backend_registered = [] {
  RegisterGeneratorBackend(
    "CPU",
    [](int32_t index) -> std::shared_ptr<GeneratorImpl> {
      auto *bridge = EnsureCpuGeneratorBridge();
      if (bridge == nullptr) {
        // A plain MindSpore install does not ship ms_op_plugin, so the CPU Generator
        // keeps the historical seed/offset state and the RNG state API stays usable.
        MS_LOG(INFO) << "The op plugin CPU generator is unavailable; the CPU Generator uses the legacy seed state.";
        return CreateLegacySeedGeneratorImpl("CPU", index);
      }
      void *handle = bridge->create();
      if (handle == nullptr) {
        MS_EXCEPTION(RuntimeError) << "Failed to create the CPU Generator: "
                                   << BridgeError(*bridge, "op plugin is unavailable");
      }
      return std::make_shared<PluginCpuGeneratorImpl>(*bridge, index, handle);
    },
    [](const std::shared_ptr<GeneratorImpl> &generator, uint64_t increment) {
      if (auto impl = std::dynamic_pointer_cast<PluginCpuGeneratorImpl>(generator)) {
        return impl->LegacyStep(increment);
      }
      return StepLegacySeedGeneratorImpl(generator, increment);
    });
  return true;
}();
}  // namespace

void RegisterCpuGeneratorBridgeInstaller(std::function<void()> installer) {
  std::lock_guard<std::mutex> lock(BridgeMutex());
  if (BridgeInstalled() || BridgeInstaller() != nullptr) {
    return;
  }
  BridgeInstaller() = std::move(installer);
}

void InstallCpuGeneratorBridge(const CpuGeneratorBridge &bridge) {
  if (!BridgeComplete(bridge)) {
    MS_LOG(INFO) << "Op plugin CPU generator bridge is incomplete; the CPU Generator stays unavailable.";
    return;
  }
  std::lock_guard<std::mutex> lock(BridgeMutex());
  BridgeStorage() = bridge;
  BridgeInstalled() = true;
}

const CpuGeneratorBridge *GetCpuGeneratorBridge() {
  std::lock_guard<std::mutex> lock(BridgeMutex());
  return BridgeInstalled() ? &BridgeStorage() : nullptr;
}

void RefreshCpuGeneratorDefault() {
  static std::atomic<bool> settled{false};
  static std::mutex refresh_mutex;
  if (settled.load(std::memory_order_acquire)) {
    return;
  }
  std::lock_guard<std::mutex> lock(refresh_mutex);
  if (settled.load(std::memory_order_relaxed)) {
    return;
  }
  auto *bridge = EnsureCpuGeneratorBridge();
  if (bridge == nullptr) {
    return;
  }
  auto existing = GetExistingDefaultGenerator("CPU", 0);
  if (existing != nullptr && GetCpuGeneratorHandle(existing) == nullptr) {
    // The default was created before the op plugin was loaded, so it still holds the
    // legacy seed/offset state. Swap it for the plugin generator seeded from that
    // seed, otherwise the default and the plugin kernels disagree on its type.
    void *handle = bridge->create();
    if (handle == nullptr) {
      MS_LOG(WARNING) << "Failed to create the CPU Generator: " << BridgeError(*bridge, "op plugin is unavailable");
      return;
    }
    auto impl = std::make_shared<PluginCpuGeneratorImpl>(*bridge, 0, handle);
    impl->ManualSeed(existing->impl()->InitialSeed());
    ReplaceDefaultGenerator("CPU", 0, std::make_shared<Generator>(std::move(impl)));
    MS_LOG(INFO) << "The CPU default Generator switched to the op plugin implementation.";
  }
  settled.store(true, std::memory_order_release);
}

void *GetCpuGeneratorHandle(const GeneratorPtr &generator) {
  if (generator == nullptr || generator->impl() == nullptr || generator->impl()->device() != "CPU") {
    return nullptr;
  }
  auto impl = std::dynamic_pointer_cast<PluginCpuGeneratorImpl>(generator->impl());
  return impl == nullptr ? nullptr : impl->plugin_handle();
}
}  // namespace mindspore::random
