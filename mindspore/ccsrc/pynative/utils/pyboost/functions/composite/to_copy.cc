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

#include "include/pynative/utils/pyboost/functions/composite/to_copy.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "include/pynative/utils/pyboost/functions/auto_generate/functions.h"
#include "include/pynative/utils/pyboost/functions/auto_grad_reg.h"
#include "include/pynative/utils/pyboost/functions/composite/composite_utils.h"
#include "include/pynative/utils/pyboost/functions/composite/empty_like.h"
#include "include/pynative/utils/pyboost/functions/composite/to_base.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/pynative/utils/runtime/auto_grad_guard.h"
#include "include/pynative/utils/runtime/meta_tensor_utils.h"
#include "include/pynative/utils/runtime/op_runner.h"
#include "include/utils/pynative/dispatch/ms_dispatch.h"
#include "mindspore/ops/include/op_enum.h"
#include "mindspore/ops/ops_utils/memory_overlap.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "view/view_strides_calculator.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
device::DeviceType ResolveCopyDevice(const tensor::TensorPtr &self, const std::optional<Int64ImmPtr> &device) {
  using device::DeviceType;
  if (!device) {
    return GetDeviceTypeChecked(self);
  }
  const auto target = GetDeviceName(self, device);
  // An explicit Meta target only needs shape and dtype, even for an uninitialized strided input.
  if (!self->has_sparse_storage() && target == DeviceType::kMeta) {
    return DeviceType::kMeta;
  }
  const auto source = GetDeviceTypeChecked(self);
  if (target == source) {
    return source;
  }
  if (self->has_sparse_storage()) {
    MS_EXCEPTION(TypeError) << "Sparse Tensor device migration to this backend is not registered.";
  }
  if (source == DeviceType::kMeta) {
    MS_LOG(EXCEPTION) << "Cannot copy from tensor which is on meta device, there is no data.";
  }
  return target;
}

bool IsPlainLayout(const tensor::TensorPtr &tensor) {
  return tensor->format() == Format::DEFAULT_FORMAT || tensor->format() == Format::ND;
}

int64_t CheckedSizeProduct(int64_t lhs, int64_t rhs) {
  if (rhs != 0 && lhs > std::numeric_limits<int64_t>::max() / rhs) {
    MS_EXCEPTION(ValueError) << "Tensor.to: sizes and strides exceed the supported storage size.";
  }
  return lhs * rhs;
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

tensor::TensorPtr CreateCopyTarget(const tensor::TensorPtr &self, device::DeviceType target_device,
                                   const Int64ImmPtr &dtype, const BoolImmPtr &non_blocking) {
  TensorStorageInfoPtr storage_info;
  if (IsPlainLayout(self)) {
    storage_info = ComputeCopyStorageInfo(self, static_cast<TypeId>(dtype->value()));
  }

  const auto source_device = self->device_type();
  std::optional<Int64ImmPtr> device_enum;
  if (source_device != target_device) {
    device_enum = DeviceTypeToEnum(target_device);
  }
  const bool pin_memory = non_blocking->value() && target_device == device::DeviceType::kCPU;
  auto output = pyboost::empty_like(self, dtype, device_enum, std::make_shared<BoolImm>(pin_memory));
  if (storage_info == nullptr) {
    return output;
  }
  auto device_context = runtime::OpRunner::GetDeviceContext(target_device);
  std::vector<tensor::TensorPtr> views;
  PyBoostUtils::CreateOutputTensor(device_context, output, storage_info, &views);
  views.front()->set_format(output->format());
  return views.front();
}

tensor::TensorPtr ToCopyDefault(const tensor::TensorPtr &self, device::DeviceType target_device,
                                const Int64ImmPtr &dtype, const BoolImmPtr &non_blocking) {
  if (self->has_sparse_storage()) {
    if (self->data_type_c() == dtype->value()) {
      return pyboost::clone(self);
    }
    // Sparse Cast already allocates independent indices and values.
    return pyboost::cast(self, dtype);
  }
  if (target_device == device::DeviceType::kMeta) {
    const auto target_dtype = static_cast<TypeId>(dtype->value());
    TensorStorageInfoPtr storage_info;
    if (self->device_address() != nullptr && IsPlainLayout(self) && !ops::IsDynamic(self->shape())) {
      storage_info = ComputeCopyStorageInfo(self, target_dtype);
    }
    return runtime::CreateMetaOutputTensor(target_dtype, self->shape(), storage_info);
  }
  auto output = CreateCopyTarget(self, target_device, dtype, non_blocking);
  return pyboost::inplace_copy(output, self, non_blocking);
}

std::optional<Int64ImmPtr> ParseToCopyDevice(const StringImmPtr &device) {
  if (device == nullptr) {
    return std::nullopt;
  }
  const auto value = ops::StringToEnumImpl("ToDevice", "device", device->value());
  return std::make_shared<Int64Imm>(value);
}

Int64ImmPtr ResolveCopyDtype(const tensor::TensorPtr &input, const std::optional<Int64ImmPtr> &dtype) {
  if (!dtype || *dtype == nullptr) {
    return std::make_shared<Int64Imm>(input->data_type_c());
  }
  const auto value = (*dtype)->value();
  const auto type = static_cast<TypeId>(value);
  if (static_cast<int64_t>(type) != value) {
    MS_EXCEPTION(TypeError) << "Invalid dtype for ToCopy: " << value;
  }
  (void)TypeIdToType(type);
  return *dtype;
}

tensor::TensorPtr ToCopyImpl(const tensor::TensorPtr &self, const std::optional<Int64ImmPtr> &device,
                             const std::optional<Int64ImmPtr> &dtype, const StringImmPtr &layout,
                             const BoolImmPtr &non_blocking) {
  MS_EXCEPTION_IF_NULL(self);
  MS_EXCEPTION_IF_NULL(non_blocking);
  const auto target_device = ResolveCopyDevice(self, device);
  if (pynative::ShouldDispatch(self)) {
    py::gil_scoped_acquire gil;
    auto handle_callback = [](const py::args &args) {
      constexpr size_t kToCopyArgCount = 5;
      if (args.size() != kToCopyArgCount) {
        MS_EXCEPTION(TypeError) << "ToCopy expects five positional arguments.";
      }
      auto source = pynative::UnpackArg<tensor::TensorPtr>(args, 0);
      // A delegated None is explicit. Only an omitted native dtype requests the full source options.
      std::optional<Int64ImmPtr> new_dtype = pynative::UnpackArg<Int64ImmPtr>(args, 1);
      auto new_device = ParseToCopyDevice(pynative::UnpackArg<StringImmPtr>(args, 2));
      auto new_layout = pynative::UnpackArg<StringImmPtr>(args, 3);
      auto new_non_blocking = pynative::UnpackArg<BoolImmPtr>(args, 4);
      return ToCopyImpl(source, new_device, new_dtype, new_layout, new_non_blocking);
    };
    StringImmPtr device_name;
    if (device || !dtype) {
      device_name = std::make_shared<StringImm>(device::GetDeviceNameByType(target_device));
    }
    const auto dispatch_dtype = dtype ? *dtype : std::make_shared<Int64Imm>(self->data_type_c());
    const auto dispatch_layout = dtype ? layout : std::make_shared<StringImm>(tensor::TensorLayoutName(self->layout()));
    auto [packed_args, callback, is_guard] =
      pynative::PackArgs(self, dispatch_dtype, device_name, dispatch_layout, non_blocking);
    auto output = pynative::HandleMsDispatch(handle_callback, packed_args, callback, is_guard, "ToCopy");
    if (output == nullptr) {
      MS_EXCEPTION(TypeError) << "ToCopy dispatch must return a Tensor, but got None.";
    }
    return output;
  }

  const auto target_dtype = ResolveCopyDtype(self, dtype);
  if (layout != nullptr && layout->value() != tensor::TensorLayoutName(self->layout())) {
    MS_EXCEPTION(TypeError) << "ToCopy cannot change the Tensor layout from "
                            << tensor::TensorLayoutName(self->layout()) << " to " << layout->value() << ".";
  }
  return ToCopyDefault(self, target_device, target_dtype, non_blocking);
}
}  // namespace

tensor::TensorPtr to_copy(const tensor::TensorPtr &self, const std::optional<Int64ImmPtr> &device,
                          const std::optional<Int64ImmPtr> &dtype, const BoolImmPtr &non_blocking) {
  if (dtype) {
    MS_EXCEPTION_IF_NULL(*dtype);
  }

  tensor::TensorPtr output;
  {
    RequireGradGuard no_nested_grad(false);
    output = ToCopyImpl(self, device, dtype, nullptr, non_blocking);
  }
  static const auto to_copy_grad = AutoGradFactory::Get().ops_auto_grad_registers().ToCopyGradFuncObj;
  if (to_copy_grad) {
    to_copy_grad(nullptr, self, device, dtype, non_blocking, output);
  }
  return output;
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
