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

#include "infer/ops_func_impl/foreach_norm.h"
#include <vector>
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore::ops {
namespace {
std::vector<InferInfoPtr> GetNormInputs(const InferInfoPtr &input) {
  auto elements = input->GetSequenceElements();
  if (elements.empty()) {
    MS_EXCEPTION(RuntimeError) << "For '_foreach_norm', Tensor list must have at least one tensor.";
  }
  return elements;
}

bool IsNormType(TypeId type) {
  return type == kNumberTypeFloat16 || type == kNumberTypeBFloat16 || type == kNumberTypeFloat32 ||
         type == kNumberTypeFloat64 || type == kNumberTypeComplex64 || type == kNumberTypeComplex128;
}
}  // namespace

ShapeArray ForeachNormFuncImpl::InferShape(const PrimitivePtr &, const InferInfoPtrList &input_infos) const {
  return ShapeArray(GetNormInputs(input_infos[kIndex0]).size(), ShapeVector{});
}

TypeIdList ForeachNormFuncImpl::InferType(const PrimitivePtr &, const InferInfoPtrList &input_infos) const {
  const auto elements = GetNormInputs(input_infos[kIndex0]);
  TypeIdList types;
  for (const auto &element : elements) {
    auto type = element->GetType();
    if (!IsNormType(type)) {
      MS_EXCEPTION(RuntimeError) << "For '_foreach_norm', expected a floating point or complex input tensor.";
    }
    if (!input_infos[kIndex2]->IsNone()) {
      const auto dtype = input_infos[kIndex2]->GetScalarValue<int64_t>();
      if (dtype.has_value()) {
        const auto output_type = static_cast<TypeId>(dtype.value());
        if (!IsNormType(output_type) || PromoteType(type, output_type, "ForeachNorm") != output_type) {
          MS_EXCEPTION(RuntimeError) << "For '_foreach_norm', input dtype must be convertible without narrowing "
                                        "to the specified floating point or complex dtype.";
        }
        type = output_type;
      }
    }
    types.push_back(type);
  }
  return types;
}
}  // namespace mindspore::ops
