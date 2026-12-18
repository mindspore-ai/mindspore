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

#include "infer/ops_func_impl/npu_rms_norm_backward.h"
#include <memory>
#include "abstract/dshape.h"
#include "ir/tensor.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "primitive/auto_generate/gen_ops_primitive_n.h"

namespace mindspore::ops {
BaseShapePtr NpuRmsNormBackwardFuncImpl::InferShape(const PrimitivePtr &,
                                                    const std::vector<AbstractBasePtr> &input_args) const {
  return std::make_shared<abstract::TupleShape>(
    std::vector<BaseShapePtr>{input_args[1]->GetShape()->Clone(), input_args[2]->GetShape()->Clone()});
}
TypePtr NpuRmsNormBackwardFuncImpl::InferType(const PrimitivePtr &,
                                              const std::vector<AbstractBasePtr> &input_args) const {
  return std::make_shared<Tuple>(TypePtrList{input_args[1]->GetType(), std::make_shared<TensorType>(kFloat32)});
}
ShapeArray NpuRmsNormBackwardFuncImpl::InferShape(const PrimitivePtr &, const ValuePtrList &input_values) const {
  const auto input = input_values[1]->cast<tensor::TensorPtr>();
  const auto gamma = input_values[2]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input);
  MS_EXCEPTION_IF_NULL(gamma);
  return {input->shape(), gamma->shape()};
}
TypePtrList NpuRmsNormBackwardFuncImpl::InferType(const PrimitivePtr &, const ValuePtrList &input_values) const {
  const auto input = input_values[1]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input);
  return {input->Dtype(), kFloat32};
}
REGISTER_SIMPLE_INFER(kNameNpuRmsNormBackward, NpuRmsNormBackwardFuncImpl);
}  // namespace mindspore::ops
