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

#ifndef MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_PYBOOST_NPU_STORAGE_FORMAT_H_
#define MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_PYBOOST_NPU_STORAGE_FORMAT_H_

#include "ir/tensor.h"

namespace mindspore::tensor {
using kernel::NpuStorageFormatForRank;

inline Format InferNpuStorageFormat(const TensorPtr &tensor) {
  if (tensor->format() != Format::DEFAULT_FORMAT) {
    return tensor->format();
  }
  const auto &storage = tensor->storage_info();
  return NpuStorageFormatForRank(storage == nullptr ? tensor->shape().size() : storage->ori_shape.size());
}

inline Format GetNpuStorageFormat(const TensorPtr &tensor) {
  const auto &address = tensor->device_address();
  if (address != nullptr) {
    const auto format = address->storage_format();
    if (format != Format::DEFAULT_FORMAT) {
      return format;
    }
  }
  return InferNpuStorageFormat(tensor);
}

inline void SetNpuStorageFormat(const TensorPtr &tensor, Format format) {
  const auto &address = tensor->device_address();
  if (address != nullptr && address->GetDeviceType() == device::DeviceType::kAscend) {
    address->set_storage_format(format);
  }
}

}  // namespace mindspore::tensor
#endif  // MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_PYBOOST_NPU_STORAGE_FORMAT_H_
