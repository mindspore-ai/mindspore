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

#include "infer/ops_func_impl/inplace_square.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace ops {
void CheckInplaceSquareDtype(const std::string &prim_name, TypeId input_type) {
  if (input_type == kNumberTypeBool) {
    MS_LOG(EXCEPTION) << "For '" << prim_name << "', the result of square cannot be cast to bool in place.";
  }
}

ShapeArray InplaceSquareFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  return {input_infos[0]->GetShape()};
}

std::vector<TypeId> InplaceSquareFuncImpl::InferType(const PrimitivePtr &primitive,
                                                     const InferInfoPtrList &input_infos) const {
  auto input_type = input_infos[0]->GetType();
  CheckInplaceSquareDtype(primitive->name(), input_type);
  return {input_type};
}
}  // namespace ops
}  // namespace mindspore
