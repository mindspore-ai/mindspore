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
#ifndef MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_PYBOOST_FUNCTIONS_COMPOSITE_FILL_UNINITIALIZED_H_
#define MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_PYBOOST_FUNCTIONS_COMPOSITE_FILL_UNINITIALIZED_H_

#include <vector>

#include "include/pynative/utils/pyboost/fill_uninitialized.h"
#include "include/pynative/utils/pyboost/functions/auto_generate/functions.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
// Fill the outputs of a composite empty-like function. Composite functions are
// backend agnostic, so host tensors are filled directly and Ascend tensors go
// through the backend-agnostic inplace_fill_scalar op. Callers must allocate
// the outputs first.
inline void FillUninitializedCompositeOutputs(const std::vector<tensor::TensorPtr> &outputs) {
  for (const auto &output : outputs) {
    if (output == nullptr || output->DataSize() == 0) {
      continue;
    }
    auto address = output->device_address();
    if (address == nullptr || address->GetDeviceType() == device::DeviceType::kMeta) {
      continue;
    }
    if (address->GetDeviceType() == device::DeviceType::kCPU) {
      FillUninitializedHostTensor(output);
      continue;
    }
    const auto data_type = static_cast<TypeId>(output->data_type_c());
    auto fill_value = GetDeterministicFillScalar(data_type);
    if (fill_value == nullptr) {
      MS_LOG(WARNING) << "Uninitialized memory fill does not support dtype " << TypeIdToString(data_type)
                      << ", the tensor is left uninitialized.";
      continue;
    }
    if (address->GetDeviceType() != device::DeviceType::kAscend) {
      MS_LOG(WARNING) << "Uninitialized memory fill does not support device "
                      << device::GetDeviceNameByType(address->GetDeviceType()) << ", the tensor is left uninitialized.";
      continue;
    }
    (void)inplace_fill_scalar(output, fill_value);
  }
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_PYBOOST_FUNCTIONS_COMPOSITE_FILL_UNINITIALIZED_H_
