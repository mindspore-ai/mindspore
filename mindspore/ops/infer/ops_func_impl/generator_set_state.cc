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

#include "infer/ops_func_impl/generator_set_state.h"
#include "ir/generator.h"
#include "utils/check_convert_utils.h"

namespace mindspore::ops {
TypePtr GeneratorSetStateFuncImpl::InferType(const PrimitivePtr &, const std::vector<AbstractBasePtr> &) const {
  return std::make_shared<TensorType>(kInt64);
}
BaseShapePtr GeneratorSetStateFuncImpl::InferShape(const PrimitivePtr &, const std::vector<AbstractBasePtr> &) const {
  return std::make_shared<abstract::Shape>(ShapeVector{});
}
int32_t GeneratorSetStateFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                                   const std::vector<AbstractBasePtr> &inputs) const {
  if (inputs.size() < 2 || inputs[0]->GetType()->type_id() != kObjectTypeGenerator) {
    MS_EXCEPTION(TypeError) << "GeneratorSetState requires a Generator resource and a state tensor.";
  }
  CheckAndConvertUtils::CheckTensorTypeValid("state", inputs[1]->GetType(), {kUInt8}, primitive->name());
  return OP_CHECK_SUCCESS;
}
}  // namespace mindspore::ops
