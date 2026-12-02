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

#include "infer/ops_func_impl/foreach_inplace_copy.h"

#include <algorithm>
#include <iterator>
#include "ir/tensor.h"

namespace mindspore::ops {
ShapeArray ForeachInplaceCopyFuncImpl::InferShape(const PrimitivePtr &, const InferInfoPtrList &inputs) const {
  const auto tensors = inputs[0]->GetSequenceElements();
  if (tensors.empty()) {
    MS_EXCEPTION(RuntimeError) << "For '_foreach_copy_', Tensor list must have at least one tensor.";
  }
  if (tensors.size() != inputs[1]->GetSequenceElements().size()) {
    MS_EXCEPTION(RuntimeError) << "For '_foreach_copy_', Tensor lists must have the same number of tensors.";
  }
  ShapeArray shapes;
  std::transform(tensors.begin(), tensors.end(), std::back_inserter(shapes),
                 [](const auto &tensor) { return tensor->GetShape(); });
  return shapes;
}

TypeIdList ForeachInplaceCopyFuncImpl::InferType(const PrimitivePtr &, const InferInfoPtrList &inputs) const {
  TypeIdList types;
  const auto tensors = inputs[0]->GetSequenceElements();
  std::transform(tensors.begin(), tensors.end(), std::back_inserter(types),
                 [](const auto &tensor) { return tensor->GetType(); });
  return types;
}

TypePtrList ForeachInplaceCopyFuncImpl::InferType(const PrimitivePtr &primitive, const ValuePtrList &inputs) const {
  const auto tensors = [](const ValuePtr &input) {
    const auto tuple = input->cast<ValueTuplePtr>();
    MS_EXCEPTION_IF_NULL(tuple);
    std::vector<tensor::TensorPtr> values;
    values.reserve(tuple->size());
    for (const auto &value : tuple->value()) {
      const auto tensor = value->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(tensor);
      values.push_back(tensor);
    }
    return values;
  };
  const auto dst = tensors(inputs[0]);
  const auto src = tensors(inputs[1]);
  if (dst.empty() || dst.size() != src.size()) {
    MS_EXCEPTION(RuntimeError) << "For '_foreach_copy_', expected nonempty Tensor lists with equal lengths.";
  }
  // General InferInfo retains tuple metadata but cannot inspect device or layout.
  // The PyNative entry invokes this value infer with its actual routing decision,
  // before any allocation, transfer, or kernel is submitted.
  const bool host_fallback = primitive->HasAttr(kForeachCopyHostFallbackAttr) &&
                             GetValue<bool>(primitive->GetAttr(kForeachCopyHostFallbackAttr));
  const auto requires_cpu_cast = [](TypeId type) {
    return type == kNumberTypeFloat8E4M3FN || type == kNumberTypeFloat8E5M2 || type == kNumberTypeHiFloat8 ||
           type == kNumberTypeInt4;
  };
  TypePtrList types;
  for (size_t i = 0; i < dst.size(); ++i) {
    const bool host_pair =
      (dst[i]->device_type() == device::DeviceType::kCPU && src[i]->device_type() == device::DeviceType::kAscend) ||
      (src[i]->device_type() == device::DeviceType::kCPU && dst[i]->device_type() == device::DeviceType::kAscend);
    if (host_fallback && host_pair && dst[i]->data_type() != src[i]->data_type() &&
        (requires_cpu_cast(dst[i]->data_type()) || requires_cpu_cast(src[i]->data_type()))) {
      MS_EXCEPTION(TypeError)
        << "For '_foreach_copy_', host copy fallback for cross-dtype float8_e4m3fn, "
           "float8_e5m2, hifloat8 or int4 is not supported; CPU dtype fallback is not implemented.";
    }
    types.push_back(dst[i]->Dtype());
  }
  return types;
}
}  // namespace mindspore::ops
