/**
 * Copyright 2025-2026 Huawei Technologies Co., Ltd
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

#include "include/pynative/utils/pyboost/functions/composite/to_base.h"

#include <map>
#include <memory>
#include "include/pynative/utils/pyboost/functions/composite/composite_utils.h"
#include "include/pynative/utils/pyboost/functions/composite/to_copy.h"
#include "mindspore/ops/include/op_enum.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
void CheckTensorInitialized(const tensor::TensorPtr &tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  if (tensor->has_sparse_storage()) {
    if (tensor->is_sparse()) {
      const auto &data = static_cast<const tensor::SparseCooTensorData &>(*tensor->sparse_data());
      CheckTensorInitialized(data.indices());
      CheckTensorInitialized(data.values());
    } else {
      const auto &data = static_cast<const tensor::SparseCompressedData &>(*tensor->sparse_data());
      CheckTensorInitialized(data.compressed_indices());
      CheckTensorInitialized(data.plain_indices());
      CheckTensorInitialized(data.values());
    }
    return;
  }
  if (tensor->device_address() == nullptr) {
    MS_LOG(EXCEPTION) << "The " << tensor->ToString() << " is uninitialized. "
                      << "Maybe the Tensor is create by initializer. "
                      << "You need to call Tensor.init_data before using this Tensor. "
                      << "For more detail with 'Tensor', Please refer to "
                      << "https://www.mindspore.cn/docs/zh-CN/master/api_python/mindspore/mindspore.Tensor.html";
  }
}

device::DeviceType GetDeviceTypeChecked(const tensor::TensorPtr &tensor) {
  CheckTensorInitialized(tensor);
  return tensor->device_type();
}

Int64ImmPtr DeviceTypeToEnum(device::DeviceType device_type) {
  static const std::map<device::DeviceType, Int64ImmPtr> device_map = {
    {device::DeviceType::kAscend, std::make_shared<Int64Imm>(ops::DEVICE_ASCEND)},
    {device::DeviceType::kCPU, std::make_shared<Int64Imm>(ops::DEVICE_CPU)},
    {device::DeviceType::kMeta, std::make_shared<Int64Imm>(ops::DEVICE_META_LOWER)}};
  auto iter = device_map.find(device_type);
  if (iter == device_map.end()) {
    MS_LOG(EXCEPTION) << "Not support to device for " << device_type;
  }
  return iter->second;
}

namespace {
bool CanReuseInput(const tensor::TensorPtr &self, const std::optional<Int64ImmPtr> &device,
                   const std::optional<Int64ImmPtr> &dtype) {
  if (dtype && GetValue<int64_t>(*dtype) != self->data_type_c()) {
    return false;
  }
  // Sparse tensors store device addresses on their components.
  if (self->has_sparse_storage()) {
    CheckTensorInitialized(self);
  } else if (self->device_address() == nullptr) {
    return false;
  }
  return !device || self->device_type() == GetDeviceName(self, device);
}
}  // namespace

tensor::TensorPtr ToImpl(const tensor::TensorPtr &self, const std::optional<Int64ImmPtr> &device,
                         const std::optional<Int64ImmPtr> &dtype, const BoolImmPtr &non_blocking, bool copy) {
  if (!copy && CanReuseInput(self, device, dtype)) {
    return self;
  }
  return pyboost::to_copy(self, device, dtype, non_blocking);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
