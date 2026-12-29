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

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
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
// The plugin owns the engine format. Serialize each draw and its state update on the generator.
using CPUGeneratorDraw = std::function<void(uint64_t, std::vector<uint8_t> *)>;
MS_CORE_API void WithCPUGeneratorState(const GeneratorPtr &generator, const CPUGeneratorDraw &draw);
MS_CORE_API void ManualSeedAllGenerators(uint64_t seed);
MS_CORE_API GeneratorPtr GetDefaultGenerator(const std::string &device, int32_t device_id);
}  // namespace mindspore::random
#endif
