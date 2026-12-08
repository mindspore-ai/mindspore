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

#include "infer/ops_func_impl/npu_rms_norm.h"
#include <algorithm>
#include <memory>
#include <set>
#include <string>
#include "abstract/dshape.h"
#include "ir/tensor.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"
#include "utils/check_convert_utils.h"
#include "utils/shape_utils.h"

namespace mindspore::ops {
namespace {
ShapeVector RstdShape(const PrimitivePtr &primitive, const ShapeVector &input, const ShapeVector &gamma) {
  if (IsDynamicRank(input)) {
    return {abstract::Shape::kShapeRankAny};
  }
  if (IsDynamicRank(gamma)) {
    return ShapeVector(input.size(), abstract::Shape::kShapeDimAny);
  }
  if (gamma.size() > input.size()) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', gamma rank must not exceed input rank.";
  }
  auto rstd = input;
  const auto offset = input.size() - gamma.size();
  for (size_t i = 0; i < gamma.size(); ++i) {
    if (input[offset + i] >= 0 && gamma[i] >= 0 && input[offset + i] != gamma[i]) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                               << "', gamma shape must match input's trailing dimensions.";
    }
    rstd[offset + i] = 1;
  }
  return rstd;
}
void CheckDtypes(const PrimitivePtr &primitive, const TypePtr &input, const TypePtr &gamma) {
  const std::set<TypePtr> valid = {kFloat16, kBFloat16, kFloat32};
  auto x = CheckAndConvertUtils::CheckTensorTypeValid("input", input, valid, primitive->name());
  auto g = CheckAndConvertUtils::CheckTensorTypeValid("gamma", gamma, valid, primitive->name());
  if (x->type_id() != g->type_id() && g->type_id() != kNumberTypeFloat32) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name() << "', gamma must have input's dtype or float32.";
  }
}
}  // namespace

BaseShapePtr NpuRmsNormFuncImpl::InferShape(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) const {
  const auto &input = input_args[0]->GetShape()->GetShapeVector();
  const auto &gamma = input_args[1]->GetShape()->GetShapeVector();
  return std::make_shared<abstract::TupleShape>(std::vector<BaseShapePtr>{
    std::make_shared<abstract::Shape>(input), std::make_shared<abstract::Shape>(RstdShape(primitive, input, gamma))});
}
TypePtr NpuRmsNormFuncImpl::InferType(const PrimitivePtr &primitive,
                                      const std::vector<AbstractBasePtr> &input_args) const {
  const auto input = input_args[0]->GetType();
  CheckDtypes(primitive, input, input_args[1]->GetType());
  return std::make_shared<Tuple>(TypePtrList{input, std::make_shared<TensorType>(kFloat32)});
}
ShapeArray NpuRmsNormFuncImpl::InferShape(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  const auto input = input_values[0]->cast<tensor::TensorPtr>();
  const auto gamma = input_values[1]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input);
  MS_EXCEPTION_IF_NULL(gamma);
  return {input->shape(), RstdShape(primitive, input->shape(), gamma->shape())};
}
TypePtrList NpuRmsNormFuncImpl::InferType(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  const auto input = input_values[0]->cast<tensor::TensorPtr>();
  const auto gamma = input_values[1]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input);
  MS_EXCEPTION_IF_NULL(gamma);
  CheckDtypes(primitive, std::make_shared<TensorType>(input->Dtype()), std::make_shared<TensorType>(gamma->Dtype()));
  return {input->Dtype(), kFloat32};
}
REGISTER_SIMPLE_INFER(kNameNpuRmsNorm, NpuRmsNormFuncImpl);
}  // namespace mindspore::ops
