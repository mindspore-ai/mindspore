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

#include "ir/generator.h"
#include <map>
#include <optional>
#include <random>
#include "abstract/abstract_value.h"

namespace mindspore::random {
namespace {
struct Backend {
  GeneratorFactory create;
  LegacyGeneratorStep legacy_step;
};
struct GeneratorRegistry {
  std::mutex mutex;
  std::map<std::string, Backend> backends;
  std::map<std::pair<std::string, int32_t>, GeneratorPtr> defaults;
  std::optional<uint64_t> initial_seed;
};
GeneratorRegistry &Registry() {
  static GeneratorRegistry registry;
  return registry;
}
Backend GetBackend(const std::string &device) {
  auto &registry = Registry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  auto it = registry.backends.find(device);
  if (it == registry.backends.end()) {
    MS_EXCEPTION(ValueError) << "Generator is not supported on backend " << device;
  }
  return it->second;
}
void CheckDevice(const std::string &device, int32_t index) {
  if (index < 0 || (device == "CPU" && index != 0)) {
    MS_EXCEPTION(ValueError) << "Invalid Generator device index: " << device << ":" << index;
  }
}
}  // namespace

void RegisterGeneratorBackend(const std::string &device, GeneratorFactory factory, LegacyGeneratorStep legacy_step) {
  if (!factory) MS_EXCEPTION(ValueError) << "Generator backend requires a factory.";
  auto &registry = Registry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  if (!registry.backends.emplace(device, Backend{std::move(factory), std::move(legacy_step)}).second) {
    MS_EXCEPTION(ValueError) << "Generator backend already registered: " << device;
  }
}

GeneratorPtr CreateGenerator(const std::string &device, int32_t device_id) {
  CheckDevice(device, device_id);
  auto impl = GetBackend(device).create(device_id);
  MS_EXCEPTION_IF_NULL(impl);
  return std::make_shared<Generator>(std::move(impl));
}

GeneratorPtr GetExistingDefaultGenerator(const std::string &device, int32_t device_id) {
  CheckDevice(device, device_id);
  auto &registry = Registry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  auto it = registry.defaults.find({device, device_id});
  return it == registry.defaults.end() ? nullptr : it->second;
}

void ReplaceDefaultGenerator(const std::string &device, int32_t device_id, const GeneratorPtr &generator) {
  CheckDevice(device, device_id);
  MS_EXCEPTION_IF_NULL(generator);
  auto &registry = Registry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  registry.defaults[{device, device_id}] = generator;
}

GeneratorPtr GetDefaultGenerator(const std::string &device, int32_t device_id) {
  CheckDevice(device, device_id);
  if (device == "CPU") {
    // The op plugin can be loaded after the CPU default generator was created.
    RefreshCpuGeneratorDefault();
  }
  // Construct outside the registry lock: backend initialization may call other
  // registry APIs. Only the published per-device instance owns default state.
  auto backend = GetBackend(device);
  auto &registry = Registry();
  {
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto it = registry.defaults.find({device, device_id});
    if (it != registry.defaults.end()) return it->second;
  }
  auto candidate = std::make_shared<Generator>(backend.create(device_id));
  std::lock_guard<std::mutex> lock(registry.mutex);
  auto &generator = registry.defaults[{device, device_id}];
  if (generator == nullptr) {
    std::random_device source;
    auto seed = registry.initial_seed.value_or((static_cast<uint64_t>(source()) << 32) | source());
    candidate->impl()->ManualSeed(seed);
    generator = std::move(candidate);
  }
  return generator;
}

void ManualSeedAllGenerators(uint64_t seed) {
  auto &registry = Registry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  registry.initial_seed = seed;
  for (const auto &[device, generator] : registry.defaults) {
    generator->impl()->ManualSeed(seed);
  }
}

std::pair<uint64_t, uint64_t> StepLegacyGenerator(const GeneratorPtr &generator, uint64_t increment) {
  MS_EXCEPTION_IF_NULL(generator);
  auto backend = GetBackend(generator->impl()->device());
  if (!backend.legacy_step) {
    MS_EXCEPTION(TypeError) << "Backend " << generator->impl()->device()
                            << " does not support legacy seed/offset steps.";
  }
  return backend.legacy_step(generator->impl(), increment);
}

Generator::Generator(std::shared_ptr<GeneratorImpl> impl)
    : Value(std::make_shared<GeneratorType>()), impl_(std::move(impl)) {
  MS_EXCEPTION_IF_NULL(impl_);
}

std::size_t Generator::hash() const { return std::hash<const void *>{}(impl_.get()); }

bool Generator::operator==(const Value &other) const {
  const auto *generator = dynamic_cast<const Generator *>(&other);
  return generator != nullptr && generator->impl_ == impl_;
}

abstract::AbstractBasePtr Generator::ToAbstract() {
  return std::make_shared<abstract::AbstractScalar>(shared_from_base<Value>(), std::make_shared<GeneratorType>());
}

std::string Generator::ToString() const {
  return "Generator(device=" + impl_->device() + ", index=" + std::to_string(impl_->device_id()) + ")";
}
}  // namespace mindspore::random
