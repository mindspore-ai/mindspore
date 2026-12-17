/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "infer/ops_func_impl/add_scalar.h"
#include "infer/ops_func_impl/binary_ext_op.h"
#include "mindspore/ops/ops_utils/op_utils.h"

namespace mindspore {
namespace ops {
ShapeArray AddScalarFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  return {input_infos[0]->GetShape()};
}

std::vector<TypeId> AddScalarFuncImpl::InferType(const PrimitivePtr &primitive,
                                                 const InferInfoPtrList &input_infos) const {
  const auto result = InferAddSubScalarType(primitive, input_infos);
  const auto input = input_infos[kInputIndex0]->GetType();
  const auto alpha = input_infos[kInputIndex2]->GetType();
  if (alpha == kNumberTypeFloat32 && result != kNumberTypeComplex64 && result != kNumberTypeComplex128 &&
      TensorScalarTypeLevel(input) < TensorScalarTypeLevel(kNumberTypeFloat32)) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', floating alpha need floating input, but got "
                             << TypeIdToType(input)->ToString();
  }
  if (alpha == kNumberTypeBool && input != kNumberTypeBool) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', boolean alpha need boolean input, but got "
                             << TypeIdToType(input)->ToString();
  }
  return {result};
}
}  // namespace ops
}  // namespace mindspore
