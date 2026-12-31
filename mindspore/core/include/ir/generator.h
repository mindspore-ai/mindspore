/**
 * Copyright 2022-2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_IR_GENERATOR_H_
#define MINDSPORE_CORE_IR_GENERATOR_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include "ir/tensor.h"
#include "ir/dtype.h"

namespace mindspore::random {
// State operations are synchronized by each implementation. State tensors are
// independent snapshots; only the owning backend interprets their contents.
class MS_CORE_API GeneratorImpl {
 public:
  explicit GeneratorImpl(std::string device, int32_t device_id) : device_(std::move(device)), device_id_(device_id) {}
  virtual ~GeneratorImpl() = default;
  virtual void ManualSeed(uint64_t seed) = 0;
  virtual uint64_t InitialSeed() const = 0;
  virtual tensor::TensorPtr GetState() const = 0;
  virtual void SetState(const tensor::TensorPtr &state) = 0;
  virtual std::shared_ptr<GeneratorImpl> Clone() const = 0;
  const std::string &device() const { return device_; }
  int32_t device_id() const { return device_id_; }

 protected:
  std::string device_;
  int32_t device_id_;
  mutable std::mutex mutex_;
};

class MS_CORE_API GeneratorType final : public Object {
 public:
  GeneratorType() : Object(kObjectTypeGenerator) {}
  MS_DECLARE_PARENT(GeneratorType, Object)
  TypeId generic_type_id() const override { return kObjectTypeGenerator; }
  TypePtr DeepCopy() const override { return std::make_shared<GeneratorType>(); }
  std::string ToReprString() const override { return "Generator"; }
  std::string DumpText() const override { return "Generator"; }
};

class MS_CORE_API Generator final : public Value {
 public:
  explicit Generator(std::shared_ptr<GeneratorImpl> impl);
  MS_DECLARE_PARENT(Generator, Value)
  const std::shared_ptr<GeneratorImpl> &impl() const { return impl_; }
  std::size_t hash() const override;
  bool operator==(const Value &other) const override;
  abstract::AbstractBasePtr ToAbstract() override;
  std::string ToString() const override;

 private:
  std::shared_ptr<GeneratorImpl> impl_;
};
using GeneratorPtr = std::shared_ptr<Generator>;
using GeneratorFactory = std::function<std::shared_ptr<GeneratorImpl>(int32_t)>;
// Compatibility callback for the existing seed/offset consumers (e.g. Dropout).
// It is deliberately not a requirement on GeneratorImpl or future backends.
using LegacyGeneratorStep =
  std::function<std::pair<uint64_t, uint64_t>(const std::shared_ptr<GeneratorImpl> &, uint64_t)>;
MS_CORE_API void RegisterGeneratorBackend(const std::string &device, GeneratorFactory factory,
                                          LegacyGeneratorStep legacy_step = nullptr);
MS_CORE_API GeneratorPtr CreateGenerator(const std::string &device, int32_t device_id);
MS_CORE_API std::pair<uint64_t, uint64_t> StepLegacyGenerator(const GeneratorPtr &generator, uint64_t increment);
MS_CORE_API void ManualSeedAllGenerators(uint64_t seed);
MS_CORE_API GeneratorPtr GetDefaultGenerator(const std::string &device, int32_t device_id);
// Returns the already created default generator of a device, or nullptr when it was
// never requested. ReplaceDefaultGenerator swaps that published instance.
MS_CORE_API GeneratorPtr GetExistingDefaultGenerator(const std::string &device, int32_t device_id);
MS_CORE_API void ReplaceDefaultGenerator(const std::string &device, int32_t device_id, const GeneratorPtr &generator);
// Replaces the cached CPU default generator with the op plugin implementation once the
// plugin is loaded. A default created before the plugin holds the legacy seed state.
MS_CORE_API void RefreshCpuGeneratorDefault();

// Bridge to an external CPU generator implementation, installed by the ops layer
// that can load the op plugin beside MindSpore. The core library must not link
// libtorch, so the CPU backend borrows the plugin's at::CPUGeneratorImpl through
// these function pointers. Handles are opaque to the core.
struct CpuGeneratorBridge {
  int32_t abi_version = 0;
  void *(*create)() = nullptr;
  void (*destroy)(void *) = nullptr;
  int (*state_size)(void *) = nullptr;
  int (*get_state)(void *, uint8_t *, int) = nullptr;
  int (*set_state)(void *, const uint8_t *, int) = nullptr;
  int (*manual_seed)(void *, uint64_t) = nullptr;
  int (*initial_seed)(void *, uint64_t *) = nullptr;
  void *(*clone)(void *) = nullptr;
  int (*next_uint64)(void *, uint64_t *) = nullptr;
  const char *(*last_error)() = nullptr;
};
MS_CORE_API void RegisterCpuGeneratorBridgeInstaller(std::function<void()> installer);
MS_CORE_API void InstallCpuGeneratorBridge(const CpuGeneratorBridge &bridge);
MS_CORE_API const CpuGeneratorBridge *GetCpuGeneratorBridge();
// Returns the plugin handle owned by a CPU Generator, or nullptr for other generators.
MS_CORE_API void *GetCpuGeneratorHandle(const GeneratorPtr &generator);

// The historical seed/offset Generator state. GPU keeps it, and CPU installs without
// the op plugin CPU generator fall back to it so the public RNG state API keeps working.
MS_CORE_API std::shared_ptr<GeneratorImpl> CreateLegacySeedGeneratorImpl(const std::string &device, int32_t index);
MS_CORE_API std::pair<uint64_t, uint64_t> StepLegacySeedGeneratorImpl(const std::shared_ptr<GeneratorImpl> &impl,
                                                                      uint64_t increment);
}  // namespace mindspore::random
#endif
