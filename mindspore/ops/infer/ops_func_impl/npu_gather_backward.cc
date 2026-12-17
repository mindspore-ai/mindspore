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

#include "infer/ops_func_impl/npu_gather_backward.h"

#include <string>
#include <memory>
#include <vector>

#include "abstract/ops/primitive_infer_map.h"
#include "utils/check_convert_utils.h"
#include "mindapi/helper.h"
#include "ops_utils/op_utils.h"

namespace mindspore {
namespace ops {

namespace {
constexpr size_t kGradIndex = 0;
constexpr size_t kSelfSizeIndex = 1;
constexpr size_t kDimIndex = 2;
constexpr size_t kIndexIndex = 3;
constexpr size_t kSparseGradIndex = 4;
}  // namespace

ShapeArray NpuGatherBackwardFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                 const InferInfoPtrList &input_infos) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();

  auto &grad_info = input_infos[kGradIndex];
  auto &index_info = input_infos[kIndexIndex];
  auto self_size_opt = input_infos[kSelfSizeIndex]->GetArrayValue<int64_t>();
  if (!self_size_opt.has_value()) {
    ShapeVector dyn_rank{abstract::Shape::kShapeRankAny};
    return {dyn_rank};
  }

  auto self_size = self_size_opt.value();
  ShapeVector out_shape;
  out_shape.reserve(self_size.size());
  for (size_t i = 0; i < self_size.size(); ++i) {
    if (self_size.IsValueUnknown(i)) {
      out_shape.push_back(abstract::Shape::kShapeDimAny);
      continue;
    }
    int64_t dim_size = self_size[i];
    if (dim_size < 0) {
      MS_EXCEPTION(ValueError) << "For '" << op_name << "', the " << i << "th dimension of 'self_size' must be "
                               << "greater than or equal to 0, but got " << dim_size;
    }
    out_shape.push_back(dim_size);
  }

  // The dense output has the same rank as `grad` and `index`; ACLNN scatter-add requires it.
  auto grad_shape = grad_info->GetShape();
  auto index_shape = index_info->GetShape();
  if (!grad_info->IsDynamicRank() && !index_info->IsDynamicRank()) {
    if (grad_shape.size() != index_shape.size() || grad_shape.size() != out_shape.size()) {
      MS_EXCEPTION(ValueError) << "For '" << op_name
                               << "', the dimensions of grad and self_size must be equal to the dimension of index: "
                               << index_shape.size() << ", but got the dimension of grad: " << grad_shape.size()
                               << ", the dimension of self_size: " << out_shape.size();
    }
  }
  auto index_type = index_info->GetType();
  if (index_type != kNumberTypeInt32 && index_type != kNumberTypeInt64) {
    MS_EXCEPTION(TypeError) << "For '" << op_name << "', the dtype of 'index' must be int32 or int64, but got "
                            << TypeIdToString(index_type) << ".";
  }
  if (!grad_info->IsDynamicRank() && !index_info->IsDynamicRank() && grad_shape != index_shape) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', 'grad' and 'index' must have the same shape.";
  }
  auto dim_opt = input_infos[kDimIndex]->GetScalarValue<int64_t>();
  if (dim_opt.has_value()) {
    int64_t dim_value = dim_opt.value();
    int64_t rank = static_cast<int64_t>(out_shape.size());
    if (dim_value < -rank || dim_value >= rank) {
      MS_EXCEPTION(ValueError) << "For '" << op_name << "', the value of 'dim' should be in [-" << rank << ", " << rank
                               << "), but got " << dim_value;
    }
  }
  return {out_shape};
}

std::vector<TypeId> NpuGatherBackwardFuncImpl::InferType(const PrimitivePtr &primitive,
                                                         const InferInfoPtrList &input_infos) const {
  MS_EXCEPTION_IF_NULL(primitive);
  return {input_infos[kGradIndex]->GetType()};
}

}  // namespace ops
}  // namespace mindspore
