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

#include "infer/ops_func_impl/npu_swiglu.h"
#include <memory>
#include <optional>
#include <set>
#include "abstract/dshape.h"
#include "ir/tensor.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "ops_utils/op_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"
#include "utils/check_convert_utils.h"
#include "utils/shape_utils.h"

namespace mindspore::ops {
namespace {
ShapeVector SwigluShape(const PrimitivePtr &primitive, const ShapeVector &input, const std::optional<int64_t> &dim) {
  if (IsDynamicRank(input)) {
    return input;
  }
  constexpr size_t kMaxRank = 8;
  if (input.empty() || input.size() > kMaxRank) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', input rank must be in [1, 8].";
  }
  const auto rank = SizeToLong(input.size());
  if (!dim.has_value()) {
    return ShapeVector(input.size(), abstract::Shape::kShapeDimAny);
  }
  auto axis = dim.value();
  if (axis < -rank || axis >= rank) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', dim must be in [-" << rank << ", " << rank << ").";
  }
  axis = axis < 0 ? axis + rank : axis;
  auto output = input;
  if (output[axis] >= 0) {
    if (output[axis] % 2 != 0) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                               << "', the input dimension selected by dim must be even.";
    }
    output[axis] /= 2;
  }
  return output;
}
}  // namespace

BaseShapePtr NpuSwigluFuncImpl::InferShape(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) const {
  const auto &input_shape = input_args[0]->GetShape()->GetShapeVector();
  const auto dim = GetScalarValue<int64_t>(input_args[1]->GetValue());
  return std::make_shared<abstract::Shape>(SwigluShape(primitive, input_shape, dim));
}

TypePtr NpuSwigluFuncImpl::InferType(const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) const {
  const auto input_type = input_args[0]->GetType();
  const std::set<TypePtr> valid = {kFloat16, kBFloat16, kFloat32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input", input_type, valid, primitive->name());
  return input_type;
}

ShapeArray NpuSwigluFuncImpl::InferShape(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  const auto input = input_values[0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input);
  return {SwigluShape(primitive, input->shape(), GetScalarValue<int64_t>(input_values[1]))};
}

TypePtrList NpuSwigluFuncImpl::InferType(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  const auto input = input_values[0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input);
  const std::set<TypePtr> valid = {kFloat16, kBFloat16, kFloat32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input", std::make_shared<TensorType>(input->Dtype()), valid,
                                                   primitive->name());
  return {input->Dtype()};
}
REGISTER_SIMPLE_INFER(kNameNpuSwiglu, NpuSwigluFuncImpl);
}  // namespace mindspore::ops
