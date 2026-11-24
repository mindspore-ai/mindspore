/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_ASCEND_ACLNN_RANDOM_GENERATOR_H_
#define MINDSPORE_ASCEND_ACLNN_RANDOM_GENERATOR_H_
#include <algorithm>
#include <limits>
#include <optional>
#include <vector>
#include <string>
#include "ir/tensor.h"
#include "ir/generator.h"
#include "plugin/ascend/res_manager/ascend_generator.h"
#include "utils/ascend_soc_version.h"

namespace mindspore::kernel {
// On A5 and newer, initialize CANN's PyTorch random mode once. Older devices are unchanged.
// Only kernels using this CANN setting call this function; it does not select a sampling policy.
void EnsurePytorchRandomModeInitialized();
// Compute the counter increment without configuring CANN or modifying Generator state.
uint64_t RandomIncrement(const ShapeVector &shape, const ShapeVector &strides, TypeId dtype,
                         std::optional<uint64_t> range = std::nullopt);
inline uint64_t RandomIncrement(const tensor::TensorPtr &tensor, std::optional<uint64_t> range = std::nullopt) {
  return RandomIncrement(tensor->shape(), tensor->stride(), tensor->data_type(), range);
}

inline std::shared_ptr<device::ascend::AscendGeneratorImpl> ResolveAscendGenerator(
    const std::optional<random::GeneratorPtr> &generator, uint32_t device_id) {
  auto handle = generator.has_value() ? generator.value() :
    random::GetDefaultGenerator("Ascend", static_cast<int32_t>(device_id));
  MS_EXCEPTION_IF_NULL(handle);
  auto impl = std::dynamic_pointer_cast<device::ascend::AscendGeneratorImpl>(handle->impl());
  if (impl == nullptr) MS_EXCEPTION(ValueError) << "Expected an Ascend Generator.";
  if (impl->device_id() != static_cast<int32_t>(device_id)) {
    MS_EXCEPTION(ValueError) << "Generator device does not match the execution device.";
  }
  return impl;
}
}  // namespace mindspore::kernel
#endif
