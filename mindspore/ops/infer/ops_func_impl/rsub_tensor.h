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

#ifndef MINDSPORE_OPS_INFER_OPS_FUNC_IMPL_RSUB_TENSOR_H_
#define MINDSPORE_OPS_INFER_OPS_FUNC_IMPL_RSUB_TENSOR_H_

#include <vector>
#include "ops/ops_func_impl/op_func_impl.h"

namespace mindspore::ops {
class OPS_API RsubTensorFuncImpl : public OpFuncImpl {
 public:
  // PyNative creates the output in RsubTensorAscendCustomize. Graph inference is not provided.
  ShapeArray InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override {
    MS_EXCEPTION(RuntimeError) << "RsubTensor standard inference is not supported. Use Ascend PyNative mode.";
  }
  std::vector<TypeId> InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const override {
    MS_EXCEPTION(RuntimeError) << "RsubTensor standard inference is not supported. Use Ascend PyNative mode.";
  }
  bool GeneralInferRegistered() const override { return true; }
};
}  // namespace mindspore::ops
#endif  // MINDSPORE_OPS_INFER_OPS_FUNC_IMPL_RSUB_TENSOR_H_
