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

#include "infer/ops_func_impl/generator.h"
#include "ir/generator.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "utils/check_convert_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_g.h"

namespace mindspore::ops {
ShapeArray GeneratorFuncImpl::InferShape(const PrimitivePtr &, const ValuePtrList &) const { return {{}, {}}; }
TypePtrList GeneratorFuncImpl::InferType(const PrimitivePtr &, const ValuePtrList &) const { return {kInt64, kInt64}; }
int32_t GeneratorFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &inputs) const {
  if (inputs.size() < 2 || inputs[0]->GetType()->type_id() != kObjectTypeGenerator) {
    MS_EXCEPTION(TypeError) << "Generator step requires a Generator resource and an int64 step tensor.";
  }
  CheckAndConvertUtils::CheckTensorTypeValid("step", inputs[1]->GetType(), {kInt64}, primitive->name());
  return OP_CHECK_SUCCESS;
}
BaseShapePtr GeneratorFuncImpl::InferShape(const PrimitivePtr &, const std::vector<AbstractBasePtr> &) const {
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{
    std::make_shared<abstract::Shape>(ShapeVector{}), std::make_shared<abstract::Shape>(ShapeVector{})});
}
TypePtr GeneratorFuncImpl::InferType(const PrimitivePtr &, const std::vector<AbstractBasePtr> &) const {
  return std::make_shared<Tuple>(
    TypePtrList{std::make_shared<TensorType>(kInt64), std::make_shared<TensorType>(kInt64)});
}
REGISTER_SIMPLE_INFER(kNameGenerator, GeneratorFuncImpl)
}  // namespace mindspore::ops
