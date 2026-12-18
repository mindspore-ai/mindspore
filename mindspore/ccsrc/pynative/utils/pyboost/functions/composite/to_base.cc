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

#include <algorithm>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "include/pynative/utils/pyboost/functions/auto_generate/functions.h"
#include "include/pynative/utils/pyboost/functions/composite/empty_like.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/pynative/utils/runtime/meta_tensor_utils.h"
#include "include/pynative/utils/runtime/op_runner.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "view/view_strides_calculator.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
Int64ImmPtr GetDeviceByDeviceType(device::DeviceType device_type) {
  static std::map<device::DeviceType, Int64ImmPtr> device_map = {
    {device::DeviceType::kAscend, MakeValue<int64_t>(static_cast<int64_t>(Device::DEVICE_ASCEND))->cast<Int64ImmPtr>()},
    {device::DeviceType::kCPU, MakeValue<int64_t>(static_cast<int64_t>(Device::DEVICE_CPU))->cast<Int64ImmPtr>()}};
  auto iter = device_map.find(device_type);
  if (iter == device_map.end()) {
    MS_LOG(EXCEPTION) << "Not support to device for " << device_type;
  }
  return iter->second;
}

namespace {
bool IsPlainLayout(const tensor::TensorPtr &tensor) {
  return tensor->format() == Format::DEFAULT_FORMAT || tensor->format() == Format::ND;
}

int64_t CheckedSizeProduct(int64_t lhs, int64_t rhs) {
  if (rhs != 0 && lhs > std::numeric_limits<int64_t>::max() / rhs) {
    MS_EXCEPTION(ValueError) << "Tensor.to: sizes and strides exceed the supported storage size.";
  }
  return lhs * rhs;
}

bool IsNonOverlappingAndDense(const ShapeVector &shape, const ShapeVector &strides) {
  std::vector<size_t> axes;
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    if (shape[axis] > 1) {
      axes.push_back(axis);
    }
  }
  std::sort(axes.begin(), axes.end(), [&strides](size_t lhs, size_t rhs) { return strides[lhs] < strides[rhs]; });
  int64_t expected_stride = 1;
  for (const auto axis : axes) {
    if (strides[axis] != expected_stride) {
      return false;
    }
    expected_stride = CheckedSizeProduct(expected_stride, shape[axis]);
  }
  return true;
}

ShapeVector InferDenseStrides(const ShapeVector &shape, const ShapeVector &strides) {
  std::vector<size_t> axes(shape.size());
  std::iota(axes.rbegin(), axes.rend(), size_t{0});
  // Start in row-major order. Resolve nonzero strides from fastest to slowest.
  // A zero stride or an equal stride with no swap leaves the comparison undecided.
  for (size_t i = 1; i < axes.size(); ++i) {
    size_t position = i;
    for (size_t j = i; j > 0; --j) {
      const auto lhs = axes[j - 1];
      const auto rhs = axes[position];
      if (strides[lhs] == 0 || strides[rhs] == 0) {
        continue;
      }
      if (strides[lhs] < strides[rhs]) {
        break;
      }
      if (strides[lhs] > strides[rhs] || shape[lhs] > shape[rhs]) {
        std::swap(axes[j - 1], axes[position]);
        position = j - 1;
      }
    }
  }
  ShapeVector result(shape.size());
  int64_t stride = 1;
  for (const auto axis : axes) {
    result[axis] = stride;
    stride = CheckedSizeProduct(stride, std::max<int64_t>(1, shape[axis]));
  }
  return result;
}

TensorStorageInfoPtr ComputeCopyStorageInfo(const tensor::TensorPtr &tensor, TypeId dtype) {
  const auto &shape = tensor->shape();
  if (ops::IsDynamic(shape)) {
    MS_EXCEPTION(ValueError) << "Tensor.to requires a concrete input shape.";
  }
  // Check the suffix products used by Tensor::stride() even when an earlier axis is empty.
  const auto span = std::accumulate(shape.rbegin(), shape.rend(), int64_t{1}, CheckedSizeProduct);
  (void)CheckedSizeProduct(span, static_cast<int64_t>(abstract::TypeIdSize(dtype)));

  if (tensor->storage_info() == nullptr) {
    return nullptr;
  }
  auto strides = tensor->stride();
  if (shape.size() != strides.size() ||
      std::any_of(strides.begin(), strides.end(), [](int64_t stride) { return stride < 0; })) {
    MS_EXCEPTION(ValueError) << "Tensor.to received invalid input strides.";
  }
  // Empty tensors are contiguous for Preserve even when their recorded strides are arbitrary.
  if (span != 0 && !IsNonOverlappingAndDense(shape, strides)) {
    strides = InferDenseStrides(shape, strides);
  }
  auto backing_strides = ops::GetOriStrides(shape);
  if (strides == backing_strides) {
    return nullptr;
  }
  const bool contiguous = span == 0 || ops::IsContiguous(shape, strides);
  return std::make_shared<TensorStorageInfo>(shape, std::move(strides), shape, std::move(backing_strides), contiguous);
}
}  // namespace

void CheckTensorInitialized(const tensor::TensorPtr &tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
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
  return tensor->device_address()->GetDeviceType();
}

tensor::TensorPtr ToProcessor::Run() const {
  ValidateDeviceConversion();
  if (CanReuseInput()) {
    return tensor_;
  }
  return ToCopy();
}

void ToProcessor::ValidateDeviceConversion() const {
  using device::DeviceType;
  // An explicit Meta target only needs shape and dtype, even for an uninitialized input.
  if (device_type_ == DeviceType::kMeta) {
    return;
  }
  if (GetDeviceTypeChecked(tensor_) == DeviceType::kMeta) {
    MS_LOG(EXCEPTION) << "Cannot copy from tensor which is on meta device, there is no data.";
  }
}

bool ToProcessor::CanReuseInput() const {
  return !copy_ && tensor_->device_address() != nullptr && tensor_->device_type() == device_type_ &&
         tensor_->data_type() == dtype_;
}

tensor::TensorPtr ToProcessor::ToCopy() const {
  if (device_type_ == device::DeviceType::kMeta) {
    TensorStorageInfoPtr storage_info;
    if (tensor_->device_address() != nullptr && IsPlainLayout(tensor_) && !ops::IsDynamic(tensor_->shape())) {
      storage_info = ComputeCopyStorageInfo(tensor_, dtype_);
    }
    return runtime::CreateMetaOutputTensor(dtype_, tensor_->shape(), storage_info);
  }
  auto output = CreateCopyTarget();
  return pyboost::inplace_copy(output, tensor_, std::make_shared<BoolImm>(non_blocking_));
}

tensor::TensorPtr ToProcessor::CreateCopyTarget() const {
  using device::DeviceType;
  // Native CPU fallback normalizes non-contiguous inputs, including the destination of InplaceCopy.
  const bool supports_strides =
    device_type_ == DeviceType::kAscend || (device_type_ == DeviceType::kCPU && ops::IsOpPluginKernel("InplaceCopy"));
  TensorStorageInfoPtr storage_info;
  if (supports_strides && IsPlainLayout(tensor_)) {
    storage_info = ComputeCopyStorageInfo(tensor_, dtype_);
  }

  const auto source_device = tensor_->device_type();
  std::optional<Int64ImmPtr> device;
  if (source_device != device_type_) {
    device = GetDeviceByDeviceType(device_type_);
  }
  const bool pin_memory = non_blocking_ && device_type_ == DeviceType::kCPU && source_device == DeviceType::kAscend;
  auto dtype = std::make_shared<Int64Imm>(static_cast<int64_t>(dtype_));
  auto output = pyboost::empty_like(tensor_, dtype, device, std::make_shared<BoolImm>(pin_memory));
  if (storage_info == nullptr) {
    return output;
  }
  auto device_context = runtime::OpRunner::GetDeviceContext(device_type_);
  std::vector<tensor::TensorPtr> views;
  PyBoostUtils::CreateOutputTensor(device_context, output, storage_info, &views);
  views.front()->set_format(output->format());
  return views.front();
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
