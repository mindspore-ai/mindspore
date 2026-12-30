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
// Keep the seed/offset prefix for legacy consumers. CPU plugin draws also need
// the engine snapshot, including any cached normal variate after an odd draw.
class LegacySeedGeneratorImpl final : public GeneratorImpl {
 public:
  LegacySeedGeneratorImpl(std::string device, int32_t index) : GeneratorImpl(std::move(device), index) {}
  void ManualSeed(uint64_t seed) override {
    std::lock_guard<std::mutex> lock(mutex_);
    state_ = {seed, 0};
    engine_state_.clear();
  }
  uint64_t InitialSeed() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    return state_[0];
  }
  tensor::TensorPtr GetState() const override {
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t length = engine_state_.size();
    const auto size = sizeof(state_) + (length == 0 ? 0 : sizeof(length) + length);
    auto tensor = std::make_shared<tensor::Tensor>(kNumberTypeUInt8, ShapeVector{static_cast<int64_t>(size)});
    auto *data = static_cast<uint8_t *>(tensor->data_c());
    std::memcpy(data, state_.data(), sizeof(state_));
    if (!engine_state_.empty()) {
      std::memcpy(data + sizeof(state_), &length, sizeof(length));
      std::memcpy(data + sizeof(state_) + sizeof(length), engine_state_.data(), length);
    }
    return tensor;
  }
  void SetState(const tensor::TensorPtr &tensor) override {
    MS_EXCEPTION_IF_NULL(tensor);
    const auto size = tensor->DataSize();
    if (tensor->data_type() != kNumberTypeUInt8 || tensor->shape().size() != 1 || size < sizeof(state_) ||
        (device_ != "CPU" && size != sizeof(state_))) {
      MS_EXCEPTION(ValueError) << "Invalid " << device_ << " Generator state.";
    }
    const auto *data = static_cast<const uint8_t *>(tensor->data_c());
    uint64_t length = 0;
    if (size > sizeof(state_)) {
      constexpr auto header_size = sizeof(state_) + sizeof(length);
      if (size <= header_size) {
        MS_EXCEPTION(ValueError) << "Incomplete CPU Generator state.";
      }
      std::memcpy(&length, data + sizeof(state_), sizeof(length));
      if (length != size - header_size) {
        MS_EXCEPTION(ValueError) << "Invalid CPU Generator engine state length.";
      }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    engine_state_.assign(data + size - length, data + size);
    std::memcpy(state_.data(), data, sizeof(state_));
  }
  void Draw(const CPUGeneratorDraw &draw) {
    std::lock_guard<std::mutex> lock(mutex_);
    draw(state_[0], &engine_state_);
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
  std::vector<uint8_t> engine_state_;
};
const bool registered = [] {
  for (const auto &device : {"CPU", "GPU"}) {
    RegisterGeneratorBackend(
      device, [device](int32_t index) { return std::make_shared<LegacySeedGeneratorImpl>(device, index); },
      [](const std::shared_ptr<GeneratorImpl> &generator, uint64_t increment) {
        auto impl = std::dynamic_pointer_cast<LegacySeedGeneratorImpl>(generator);
        MS_EXCEPTION_IF_NULL(impl);
        return impl->Step(increment);
      });
  }
  return true;
}();
}  // namespace

void WithCPUGeneratorState(const GeneratorPtr &generator, const CPUGeneratorDraw &draw) {
  MS_EXCEPTION_IF_NULL(generator);
  auto impl = std::dynamic_pointer_cast<LegacySeedGeneratorImpl>(generator->impl());
  if (impl == nullptr || impl->device() != "CPU") {
    MS_EXCEPTION(ValueError) << "Expected a CPU Generator.";
  }
  impl->Draw(draw);
}
}  // namespace mindspore::random
