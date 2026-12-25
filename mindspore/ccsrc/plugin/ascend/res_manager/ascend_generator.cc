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

#include "plugin/ascend/res_manager/ascend_generator.h"
#include <cstring>
#include <limits>

namespace mindspore::device::ascend {
PhiloxState AscendGeneratorImpl::PhiloxEngineInputs(uint64_t increment) {
  if (increment > std::numeric_limits<uint64_t>::max() - 3) {
    MS_EXCEPTION(ValueError) << "Philox increment exceeds the supported range.";
  }
  increment = ((increment + 3) / 4) * 4;
  std::lock_guard<std::mutex> lock(mutex_);
  auto result = state_;
  state_.offset += increment;
  return result;
}
void AscendGeneratorImpl::ManualSeed(uint64_t seed) {
  std::lock_guard<std::mutex> lock(mutex_);
  state_ = {seed, 0};
}
uint64_t AscendGeneratorImpl::InitialSeed() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return state_.seed;
}
tensor::TensorPtr AscendGeneratorImpl::GetState() const {
  auto tensor = std::make_shared<tensor::Tensor>(kNumberTypeUInt8, ShapeVector{16});
  std::lock_guard<std::mutex> lock(mutex_);
  std::memcpy(tensor->data_c(), &state_.seed, sizeof(uint64_t));
  std::memcpy(static_cast<uint8_t *>(tensor->data_c()) + sizeof(uint64_t), &state_.offset, sizeof(uint64_t));
  return tensor;
}
void AscendGeneratorImpl::SetState(const tensor::TensorPtr &tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  if (tensor->data_type() != kNumberTypeUInt8 || tensor->shape() != ShapeVector{16}) {
    MS_EXCEPTION(ValueError) << "Ascend Generator state must be a 16-byte uint8 vector.";
  }
  PhiloxState state;
  std::memcpy(&state.seed, tensor->data_c(), sizeof(uint64_t));
  std::memcpy(&state.offset, static_cast<const uint8_t *>(tensor->data_c()) + sizeof(uint64_t), sizeof(uint64_t));
  if (state.offset % 4 != 0) MS_EXCEPTION(ValueError) << "Philox offset must be a multiple of 4.";
  std::lock_guard<std::mutex> lock(mutex_);
  state_ = state;
}
std::shared_ptr<random::GeneratorImpl> AscendGeneratorImpl::Clone() const {
  auto copy = std::make_shared<AscendGeneratorImpl>(device_id_);
  copy->SetState(GetState());
  return copy;
}
namespace {
const bool registered = [] {
  random::RegisterGeneratorBackend(
    "Ascend", [](int32_t index) { return std::make_shared<AscendGeneratorImpl>(index); },
    [](const std::shared_ptr<random::GeneratorImpl> &generator, uint64_t increment) {
      auto impl = std::dynamic_pointer_cast<AscendGeneratorImpl>(generator);
      MS_EXCEPTION_IF_NULL(impl);
      auto state = impl->PhiloxEngineInputs(increment);
      return std::make_pair(state.seed, state.offset);
    });
  return true;
}();
}  // namespace
}  // namespace mindspore::device::ascend
