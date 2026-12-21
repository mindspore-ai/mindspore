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
#ifndef MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_FILL_UNINITIALIZED_H_
#define MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_FILL_UNINITIALIZED_H_

#include <vector>

#include "include/pynative/utils/pyboost/fill_uninitialized.h"
#include "include/runtime/hardware_abstract/device_context/device_context.h"
#include "ir/dtype.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
// Fill the outputs of an Ascend empty-like customize function after the output
// memory has been allocated in the device task. Tensors created with
// device="CPU" are host tensors and are filled on the host; Ascend tensors are
// filled through aclnn on the same stream.
inline void FillUninitializedAscendOutputs(const device::DeviceContext *device_context, size_t stream_id,
                                           const std::vector<tensor::TensorPtr> &outputs) {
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
    LAUNCH_ACLNN(aclnnInplaceFillScalar, device_context, stream_id, output, fill_value);
  }
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_OPS_KERNEL_ASCEND_ACLNN_PYBOOST_IMPL_CUSTOMIZE_FILL_UNINITIALIZED_H_
