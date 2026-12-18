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

#include "infer/ops_func_impl/inplace_foreach_lerp_list.h"
#include <set>
#include <vector>
#include "infer/ops_func_impl/foreach_lerp_infer_utils.h"

namespace mindspore {
namespace ops {
ShapeArray InplaceForeachLerpListFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                      const InferInfoPtrList &input_infos) const {
  const auto op_name = primitive->name();
  const auto self_elements = foreach_lerp_utils::GetSequence(primitive, input_infos[kIndex0], "self");
  const auto other_elements = foreach_lerp_utils::GetSequence(primitive, input_infos[kIndex1], "tensors1");
  const auto weight_elements = foreach_lerp_utils::GetSequence(primitive, input_infos[kIndex2], "weight");
  foreach_lerp_utils::CheckSameLength(primitive, self_elements.size(), other_elements.size());
  foreach_lerp_utils::CheckSameLength(primitive, self_elements.size(), weight_elements.size());
  ShapeArray outputs;
  outputs.reserve(self_elements.size());
  for (size_t i = 0; i < self_elements.size(); ++i) {
    const auto self_shape = self_elements[i]->GetShape();
    auto broadcast = CalBroadCastShape(self_shape, other_elements[i]->GetShape(), op_name, "self", "tensors1");
    broadcast = CalBroadCastShape(broadcast, weight_elements[i]->GetShape(), op_name);
    foreach_lerp_utils::CheckBroadcastEqualsSelf(primitive, broadcast, self_shape, i);
    outputs.push_back(self_shape);
  }
  return outputs;
}

std::vector<TypeId> InplaceForeachLerpListFuncImpl::InferType(const PrimitivePtr &primitive,
                                                              const InferInfoPtrList &input_infos) const {
  const std::set<TypeId> valid_type = {kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeBFloat16};
  const auto &prim_name = primitive->name();
  const auto self_elements = foreach_lerp_utils::GetSequence(primitive, input_infos[kIndex0], "self");
  const auto other_elements = foreach_lerp_utils::GetSequence(primitive, input_infos[kIndex1], "tensors1");
  const auto weight_elements = foreach_lerp_utils::GetSequence(primitive, input_infos[kIndex2], "weight");
  foreach_lerp_utils::CheckSameLength(primitive, self_elements.size(), other_elements.size());
  foreach_lerp_utils::CheckSameLength(primitive, self_elements.size(), weight_elements.size());
  std::vector<TypeId> element_types;
  element_types.reserve(self_elements.size());
  for (size_t i = 0; i < self_elements.size(); ++i) {
    const auto self_type = self_elements[i]->GetType();
    const auto other_type = other_elements[i]->GetType();
    const auto weight_type = weight_elements[i]->GetType();
    if (MS_UNLIKELY(self_type != other_type || self_type != weight_type)) {
      MS_EXCEPTION(TypeError) << "For '" << prim_name << "', 'self[" << i << "]', 'tensors1[" << i << "]' and 'weight["
                              << i << "]' must have the same dtype, but got " << TypeIdToString(self_type) << ", "
                              << TypeIdToString(other_type) << " and " << TypeIdToString(weight_type) << ".";
    }
    CheckAndConvertUtils::CheckTypeIdValid("self", self_type, valid_type, prim_name);
    element_types.push_back(self_type);
  }
  return element_types;
}
}  // namespace ops
}  // namespace mindspore
