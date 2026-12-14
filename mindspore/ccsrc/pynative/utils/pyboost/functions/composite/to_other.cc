/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#include "include/pynative/utils/pyboost/functions/composite/to_other.h"

#include <memory>
#include "include/pynative/utils/pyboost/functions/composite/to_base.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
tensor::TensorPtr to_other(const mindspore::tensor::TensorPtr &self, const mindspore::tensor::TensorPtr &other,
                           const mindspore::BoolImmPtr &non_blocking, const mindspore::BoolImmPtr &copy) {
  const auto target_device = GetDeviceTypeChecked(other);
  // Only an explicit to("meta") may use an uninitialized input. The dense Meta copy skips this check.
  if (target_device == device::DeviceType::kMeta && !self->has_sparse_storage()) {
    CheckTensorInitialized(self);
  }
  const auto device = DeviceTypeToEnum(target_device);
  const auto dtype = std::make_shared<Int64Imm>(other->data_type_c());
  return ToImpl(self, device, dtype, non_blocking, GetValue<bool>(copy));
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
