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

#include "infer/ops_func_impl/npu_swiglu_backward.h"
#include <memory>
#include <set>
#include "abstract/dshape.h"
#include "infer/ops_func_impl/npu_swiglu.h"
#include "ir/tensor.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"
#include "utils/check_convert_utils.h"
#include "utils/shape_utils.h"

namespace mindspore::ops {
namespace {
void CheckGradientShape(const PrimitivePtr &primitive, const ShapeVector &gradient, const ShapeVector &expected) {
  if (IsDynamicRank(gradient) || IsDynamicRank(expected)) {
    return;
  }
  if (gradient.size() != expected.size()) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', grad_output rank must match input rank.";
  }
  for (size_t i = 0; i < expected.size(); ++i) {
    if (gradient[i] >= 0 && expected[i] >= 0 && gradient[i] != expected[i]) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                               << "', grad_output shape must equal the forward output shape.";
    }
  }
}

void CheckGradientTypes(const PrimitivePtr &primitive, const TypePtr &gradient, const TypePtr &input) {
  const std::set<TypePtr> valid = {kFloat16, kBFloat16, kFloat32};
  const auto x = CheckAndConvertUtils::CheckTensorTypeValid("input", input, valid, primitive->name());
  const auto g = CheckAndConvertUtils::CheckTensorTypeValid("grad_output", gradient, valid, primitive->name());
  if (x->type_id() != g->type_id()) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name() << "', grad_output and input must have the same dtype.";
  }
}
}  // namespace

BaseShapePtr NpuSwigluBackwardFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                   const std::vector<AbstractBasePtr> &input_args) const {
  const auto expected = NpuSwigluFuncImpl().InferShape(primitive, {input_args[1], input_args[2]});
  CheckGradientShape(primitive, input_args[0]->GetShape()->GetShapeVector(), expected->GetShapeVector());
  return std::make_shared<abstract::Shape>(input_args[1]->GetShape()->GetShapeVector());
}

TypePtr NpuSwigluBackwardFuncImpl::InferType(const PrimitivePtr &primitive,
                                             const std::vector<AbstractBasePtr> &input_args) const {
  CheckGradientTypes(primitive, input_args[0]->GetType(), input_args[1]->GetType());
  return input_args[1]->GetType();
}

ShapeArray NpuSwigluBackwardFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                 const ValuePtrList &input_values) const {
  const auto gradient = input_values[0]->cast<tensor::TensorPtr>();
  const auto input = input_values[1]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(gradient);
  MS_EXCEPTION_IF_NULL(input);
  const auto expected = NpuSwigluFuncImpl().InferShape(primitive, ValuePtrList{input_values[1], input_values[2]});
  CheckGradientShape(primitive, gradient->shape(), expected[0]);
  return {input->shape()};
}

TypePtrList NpuSwigluBackwardFuncImpl::InferType(const PrimitivePtr &primitive,
                                                 const ValuePtrList &input_values) const {
  const auto gradient = input_values[0]->cast<tensor::TensorPtr>();
  const auto input = input_values[1]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(gradient);
  MS_EXCEPTION_IF_NULL(input);
  CheckGradientTypes(primitive, std::make_shared<TensorType>(gradient->Dtype()),
                     std::make_shared<TensorType>(input->Dtype()));
  return {input->Dtype()};
}
REGISTER_SIMPLE_INFER(kNameNpuSwigluBackward, NpuSwigluBackwardFuncImpl);
}  // namespace mindspore::ops
