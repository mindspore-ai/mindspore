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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PYNATIVE_UTILS_PYBOOST_FUNCTIONS_COMPOSITE_TO_BASE_H_
#define MINDSPORE_MINDSPORE_CCSRC_PYNATIVE_UTILS_PYBOOST_FUNCTIONS_COMPOSITE_TO_BASE_H_
#include <utility>
#include "ir/tensor.h"
#include "ir/value.h"
#include "mindapi/base/types.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
Int64ImmPtr GetDeviceByDeviceType(device::DeviceType device_type);
void CheckTensorInitialized(const tensor::TensorPtr &tensor);
device::DeviceType GetDeviceTypeChecked(const tensor::TensorPtr &tensor);

class ToProcessor {
 public:
  ToProcessor(tensor::TensorPtr tensor, device::DeviceType device_type, TypeId dtype, bool non_blocking, bool copy)
      : tensor_(std::move(tensor)),
        device_type_(device_type),
        dtype_(dtype),
        non_blocking_(non_blocking),
        copy_(copy) {}

  tensor::TensorPtr Run() const;

 private:
  void ValidateDeviceConversion() const;
  bool CanReuseInput() const;
  tensor::TensorPtr ToCopy() const;
  tensor::TensorPtr CreateCopyTarget() const;

  tensor::TensorPtr tensor_;
  device::DeviceType device_type_;
  TypeId dtype_;
  bool non_blocking_;
  bool copy_;
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PYNATIVE_UTILS_PYBOOST_FUNCTIONS_COMPOSITE_TO_BASE_H_
