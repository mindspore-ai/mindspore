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

#include <array>
#include <cstring>
#include "ir/generator.h"

namespace mindspore::random {
namespace {
// Preserve the existing CPU/GPU Generator state protocol. This is a host seed
// counter, not a replacement for those backends' independent sampling engines.
class LegacySeedGeneratorImpl final : public GeneratorImpl {
 public:
  LegacySeedGeneratorImpl(std::string device, int32_t index) : GeneratorImpl(std::move(device), index) {}
  void ManualSeed(uint64_t seed) override {
    std::lock_guard<std::mutex> lock(mutex_);
    state_ = {seed, 0};
  }
  uint64_t InitialSeed() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return state_[0];
  }
  tensor::TensorPtr GetState() const override {
    auto tensor = std::make_shared<tensor::Tensor>(kNumberTypeUInt8, ShapeVector{16});
    std::lock_guard<std::mutex> lock(mutex_);
    std::memcpy(tensor->data_c(), state_.data(), sizeof(state_));
    return tensor;
  }
  void SetState(const tensor::TensorPtr &tensor) override {
    MS_EXCEPTION_IF_NULL(tensor);
    if (tensor->data_type() != kNumberTypeUInt8 || tensor->shape() != ShapeVector{16}) {
      MS_EXCEPTION(ValueError) << "Legacy Generator state must be a 16-byte uint8 vector.";
    }
    std::lock_guard<std::mutex> lock(mutex_);
    std::memcpy(state_.data(), tensor->data_c(), sizeof(state_));
  }
  std::shared_ptr<GeneratorImpl> Clone() const override {
    auto copy = std::make_shared<LegacySeedGeneratorImpl>(device_, device_id_);
    copy->SetState(GetState());
    return copy;
  }
  std::pair<uint64_t, uint64_t> Step(uint64_t increment) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto result = std::make_pair(state_[0], state_[1]);
    state_[1] += increment;
    return result;
  }

 private:
  std::array<uint64_t, 2> state_{0, 0};
};
const bool registered = [] {
  // The CPU backend is registered in cpu_generator.cc: it prefers the op plugin's
  // libtorch CPUGeneratorImpl and falls back to this legacy state. Only GPU keeps
  // the legacy seed/offset state unconditionally.
  for (const auto &device : {"GPU"}) {
    RegisterGeneratorBackend(
      device, [device](int32_t index) { return CreateLegacySeedGeneratorImpl(device, index); },
      StepLegacySeedGeneratorImpl);
  }
  return true;
}();
}  // namespace

std::shared_ptr<GeneratorImpl> CreateLegacySeedGeneratorImpl(const std::string &device, int32_t index) {
  return std::make_shared<LegacySeedGeneratorImpl>(device, index);
}

std::pair<uint64_t, uint64_t> StepLegacySeedGeneratorImpl(const std::shared_ptr<GeneratorImpl> &impl,
                                                          uint64_t increment) {
  auto legacy = std::dynamic_pointer_cast<LegacySeedGeneratorImpl>(impl);
  MS_EXCEPTION_IF_NULL(legacy);
  return legacy->Step(increment);
}
}  // namespace mindspore::random
